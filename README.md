# DeepSeek-V4.1-Flash-1214 on four DGX Sparks, switchless ring

One vLLM instance, tensor parallel across four NVIDIA DGX Sparks cabled as a QSFP ring with no switch. Full 1M context, 16 concurrent sequences, stock NCCL.

Status: one home cluster, one set of runs on 15 December 2026. Treat the numbers as a single data point. The same setup with release 1017 is in [deepseek-v41-flash-1017-four-sparks-ring](https://github.com/benkatzir/deepseek-v41-flash-1017-four-sparks-ring).

## The release

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (released 14 December 2026, MIT) is a weights-only update of 1017. `config.json`, the tokenizer and DeepSeek's reference model code are byte-identical, and all 96,085 tensors keep the same names, shapes and dtypes (checked from the shard headers of both repositories). Same 510 GB download, same FP8 dense plus MXFP4 expert format, so it needs no NVFP4 build on this stack. The prompt format is unchanged.

## Hardware and software

| Item | Value |
|---|---|
| Nodes | 4 x DGX Spark (GB10, 128 GB unified memory) |
| Interconnect | 4 QSFP112 DAC cables, port 0 of each node to port 1 of the next, last back to first |
| Kernel / driver | 7.0.0-1027-nvidia / 580.196.07 |
| Tooling | [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) at `b99c9a2c31dfbae4c58b5dda368fea76aacdc9a4`, plus `launch-cluster-keepalive.patch` |
| Image | `eugr/spark-vllm-b12x@sha256:19ab778dd57f019c44caf5df91a671cf688923d1ca9fa8ce92be0c9acb46d215` |
| vLLM in image | `0.1.dev21830+g8244d1c44.d20261102`, FlashInfer 0.7.1, NCCL 2.32.3, PyTorch 2.13.0+cu130 |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `1589ebaad349c28fa53ee02584ff0b48c1728522` (476 GB on disk per node) |

## Ring setup

Before starting: update all nodes to the same DGX OS level, remove any CX7 addresses left from an older cluster layout (for example an old `/etc/netplan/40-cx7.yaml`), and reboot with the final cabling in place.

On node 1, with management IPs listed in cable order:

```bash
git clone https://github.com/eugr/spark-vllm-docker.git && cd spark-vllm-docker
./setup-cluster.sh NODE1 NODE2 NODE3 NODE4 --topology ring --mtu 1500 --dry-run
./setup-cluster.sh NODE1 NODE2 NODE3 NODE4 --topology ring --mtu 1500
./setup-cluster.sh --doctor --dry-run
```

The helper writes `/etc/netplan/98-spark-vllm-docker.yaml` on each node (two /24 subnets per cable out of 10.20.0.0/16), sets up SSH between nodes, and saves these NCCL settings for the container:

```
NCCL_ALGO=Ring
NCCL_NET_PLUGIN=none
NCCL_IB_SUBNET_AWARE_ROUTING=1
NCCL_IB_MERGE_NICS=0
```

`NCCL_ALGO=Ring` matters: nodes 1 and 3 (and 2 and 4) have no direct link.

Checks that were done here:

- `lldpctl` on every node to confirm each cable lands on the expected neighbour and port.
- `ib_write_bw -R --report_gbits -D 4` on both rails of every cable, both directions. All 16 results were about 108.8 Gb/s. A rail near 13 Gb/s means the known low-speed state; power-cycle that node with the cables left in.

The link speed shown by `ethtool` (200000) does not reveal that state. Only a throughput test does.
## Serving

Copy `deepseek-v4.1-flash-1214-4x-ring.yaml` into `recipes/4x-spark-cluster/` of the tooling repo and apply `launch-cluster-keepalive.patch` there (`git apply`), then on node 1:

```bash
./build-and-copy.sh --exp-b12x -c --copy-parallel
./hf-download.sh -c --copy-parallel deepseek-ai/DeepSeek-V4.1-Flash-1214
./run-recipe.sh recipes/4x-spark-cluster/deepseek-v4.1-flash-1214-4x-ring.yaml
```

The recipe is eugr's `4x-spark-cluster/deepseek-v4.1-flash.yaml` with the model set to 1214, `max_num_seqs` 16 (upstream 2), `max_num_batched_tokens` 8192 (upstream 4096), and an extra served name `deepseek-home` so clients keep one model name across releases.

The first start took 27 minutes (b12x preparation of the new weights). vLLM reported 14.8 GiB of KV cache per node, 12.1M tokens in total, and accepted the full 1,048,576 token context.

Verify the weights after download: every shard on every node matched the SHA-256 values Hugging Face publishes for the repository.

### Downloading while another model serves

A full-speed download on node 1 saturated the home network here, and the launcher's SSH sessions to the workers gave up after 15 seconds of silence, which took the running server down. `launch-cluster-keepalive.patch` widens that to two minutes. Throttle or schedule large downloads and copies anyway.

## API key and start on boot

`start.sh` and `deepseek-serve.service` run the recipe as a systemd service on node 1. Replace `USER` with your user name, then:

```bash
mkdir -p ~/deepseek-serve && umask 077
python3 -c "import secrets;print('VLLM_API_KEY=sk-home-'+secrets.token_urlsafe(36))" > ~/deepseek-serve/api-key.env
echo recipes/4x-spark-cluster/deepseek-v4.1-flash-1214-4x-ring.yaml > ~/deepseek-serve/active-recipe
cp start.sh ~/deepseek-serve/ && chmod 700 ~/deepseek-serve/start.sh
sudo cp deepseek-serve.service /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl enable --now deepseek-serve
```

`active-recipe` names the recipe the service starts, so switching release (for example back to 1017) is one line plus `sudo systemctl restart deepseek-serve`. The service waits until all four nodes answer over SSH with Docker running. The key is visible in process arguments on the nodes.

## Results

`bench.py` sends streaming chat requests with unique prompts, so nothing hits the prefix cache. Arguments: concurrency, approximate prompt tokens, max output tokens, `code` or `prose`. It reads the key from `VLLM_API_KEY`. Same tests and settings as the 1017 runs:

| Test | 1017 per stream | 1214 per stream | 1017 total | 1214 total | Time to first token, 1017 / 1214 |
|---|---|---|---|---|---|
| 1 stream, code | 66.4 | 110.3 | 65 | 107 | 0.2 / 0.2 s |
| 8 streams, code | 24.3 | 31.7 | 176 | 226 | 0.9 / 0.6 s |
| 16 streams, code | 16.0 | 21.5 | 230 | 311 | 1.0 / 0.8 s |
| 8 streams, 15.6K prompt each | 15.5 | 15.8 | 69 | 64 | 19.0 / 20.5 s median |
| 1 stream, 120K prompt | 66.2 | 104.7 | | | 30.3 / 39.4 s |

Decode is much faster; cold long prompts start a little later.

## Known defect of 1214

Reported in the model repository's discussions 26 and 27 and in vLLM issues 70767 and 74618, and reproduced here: while the first prompt token is still within about 128 positions, the model can corrupt its reply.

- Raw token test from discussion 27: with the first token kept, the top next-token guesses are line breaks and markup; with it replaced or dropped, the expected token has probability 1.0.
- Short conversations: "hi" gave "Hi there! How can\n can I help you today?" in 5 of 10 tries in non-thinking mode; across greetings, 2 to 6 of 10 without thinking and 0 to 3 of 10 with it.
- With a system prompt of about 135 tokens or more: 0 of 60 corrupted.
- Counting, JSON replies and parallel tool calls (six calls in one turn) passed, thinking on and off. Claude Code, Codex and OpenCode agent sessions passed; their instructions are long.

`release-probe.py` runs these checks against a running server.

Workaround used here: a LiteLLM gateway in front of the server adds one neutral system message of about 170 tokens to requests whose messages are short (under about 1,200 characters) and carry no tool definitions; longer requests are untouched. Through the gateway, short greetings were then corrupted in 0 of 120 tries. The hook is `gateway-hooks-litellm.py` (`pad_short`). It also maps the reasoning effort `medium` that Codex sends, which this model rejects with a 400, to `high`.

## Not covered

- No quality evaluation beyond the checks above.
- No standalone nccl-tests run; the TP=4 model load was the NCCL test.
- An unattended reboot of node 1 with the service enabled was not tested.

## Credit

The recipe and the patch are modified from [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) (MIT, copyright Eugene Rakhmatulin), and the ring setup uses that project's helper scripts. The defect analysis credits the reporters in the model repository's discussions 26 and 27.
