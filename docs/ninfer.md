# Run NInfer

Use the existing Docker container named `ninfer` to serve Qwen4-35B-A3B with
text/image input and tool support. The container name is independent of the
client: Pi, RikkaHub, and other OpenAI-compatible clients use the same service.

This guide operates an already provisioned container. The installers in this
repository still install the separate llama.cpp profiles; they do not create
NInfer. `docker start` reuses the container's saved arguments and mounts, so you
don't need to run `ninfer serve` separately on the host.

## Start, monitor, and stop

Before starting NInfer:

- Stop any other large model server on the GPU. The `qwen36`, `qwen36-multi`, and
  `qwen38` systemd units only coordinate with each other; they do not stop this
  Docker container. Likewise, stop NInfer before starting a llama.cpp profile.

### Start

Start the retained container:

```sh
docker start ninfer
```

### Start automatically

Keep the container's restart policy at `no`. Instead, use a user systemd service
that waits until Docker responds, then runs `docker start ninfer`. Give the
service no stop command, so logging out does not stop the model.

A user service starts when you log in. To start it at boot without logging in,
enable lingering once:

```sh
sudo loginctl enable-linger "$USER"
```

The container publishes port 13838 on every host IPv4 address, so a changed LAN
or Tailscale address doesn't stop it from starting. LAN clients still connect to
the current LAN address; reserve it on the router to keep their base URL stable.

### Monitor

Follow its logs:

```sh
docker logs -f ninfer
```

Press Ctrl+C to leave the log viewer. This does not stop the server.

A monitoring dashboard runs beside the server as the `ninfer-monitor` user
service (`~/.config/systemd/user/ninfer-monitor.service`). It is the upstream
`tools/monitor/monitor.py` sidecar, pinned to the deployed build, listening on
port 8090 of every host address, sampling `/stats` and `nvidia-smi` once a
second and keeping six hours of history. It starts and stops with
`ninfer.service`.

Open `http://<host>:8090` for scheduler occupancy, in-flight and admitted
requests, host KV use, GPU utilization and power, and host RAM. The
per-request tiles — decode and prefill throughput, TTFT, processing time, and
speculative acceptance — stay empty until the server writes a request log:
the production arguments do not include `--request-log-jsonl`, and the
dashboard computes those tiles from that file. Device KV occupancy stays empty
for a server-side reason: this build reports no device page-group counters.

### Stop

When you want to stop serving, stop the container. This interrupts active requests:

```sh
docker stop ninfer
```

## Connect and check readiness

1. Inspect the container state and its published addresses:

   ```sh
   docker inspect ninfer --format '{{.State.Status}}'
   docker port ninfer 8080/tcp
   ```

2. On the host, use `127.0.0.1` as `SERVER_HOST` in the following commands.
   From another device, use the host's LAN address or its Tailscale DNS name.
   After startup, check the service and model metadata:

   ```sh
   curl -fsS "http://SERVER_HOST:13838/health"
   curl -fsS "http://SERVER_HOST:13838/v1/models"
   ```

3. Configure your OpenAI Chat Completions client with base URL
   `http://SERVER_HOST:13838/v1` and the model ID in the profile below.

The deployment publishes port 13838 on all host IPv4 addresses (`0.0.0.0`), but
not on IPv6. Besides LAN and Tailscale clients, local virtual machines, other
containers, and any network the host joins later can reach it. Docker-published
ports bypass host firewall rules such as ufw. When you recreate the container,
keep the explicit `0.0.0.0` host IP in `-p 0.0.0.0:13838:8080`: without it,
Docker also publishes the port on IPv6, and the host has global IPv6 addresses.

The service does not validate API keys; a client that requires a value can use
the nonsecret placeholder `local`. Any device that can reach the port can invoke
the model. Tailscale encrypts traffic on its route; ordinary LAN HTTP does not.
Do not expose this unauthenticated service publicly.

### Ready state

The service is ready when the container is `running`, `/health` returns HTTP 200
with status `ok`, and `/v1/models` matches the profile's model ID, context limit,
and vision capability. A running container alone does not prove the model has
finished loading.

## Saved RTX 4090 profile

The validated profile uses these settings:

| Setting | Value |
| --- | --- |
| Model | Qwen4-35B-A3B GSQ-RCO IQ3_S, NInfer v3 artifact (`WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-NInfer-v3`) |
| n-gram table | BF16 table (`WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3`), read from its file |
| Image | `ghcr.io/iamwavecut/ninfer-all:cuda13.4-b6d5ef5d8b90` |
| Model ID | `qwen4-35b-a3b` |
| Per-request context | `229376` tokens (224K) |
| KV capacity | `917504` tokens: four full 224K windows, allocated at startup |
| Active generation requests | `4`; further requests wait |
| Sparse-attention KV | `--kv-resident 32768`: each window's KV in pinned host memory (4900 MiB in total), 700 MiB of blocks on the GPU |
| Vision | `--vision --vision-residency overlay` |
| Default reasoning effort | `medium`, which the Qwen4 template renders as `high`; overridable per request |
| Speculative decoding | DFlash2, `--draft-tokens 6 --draft-min-p 0.6` |
| KV format / Gated DeltaNet state | `rk4v4` / FP16 |
| Prefill | Concurrent prefill, 512-token chunks |
| Host cache | `2048` MiB |

The Qwen4 template accepts the reasoning efforts `xhigh`, `high`, `low`, and `off`.
The server maps `minimal` to `low`, `medium` to `high`, `max` to `xhigh`, and
`none` to `off`.

Qwen4 uses NInfer's checkpoint catalog, not the hybrid prefix cache, so
`--use-alt-prefix-caching` and `--kv-capacity auto` don't apply. The engine
allocates the KV for all four 224K windows when it starts, and GPU memory stays
flat under load. About 2.0 GiB of GPU memory remains free with a light desktop.

The sparse-attention layers read only the blocks their indexer selects, so most
of each window's KV stays in pinned host memory and the GPU caches the blocks a
step reads. This lets four full windows fit beside the experts. Pinned memory
can't be swapped or reclaimed, and the host has no swap: the server holds about
8.8 GiB of host RAM in total.

Input, image tokens, reasoning, and generated text share the context window.
224K is not an additional output allowance. The server has no fixed 16K output
cap; clients can impose their own limits. The configured Pi client reserves
4096 tokens beyond its estimated input when calculating the output allowance.

### Concurrent requests

Pi sets its output allowance to the remaining window, so each Pi request needs a
full 224K window regardless of prompt length. The server holds a full window for
each of its four generation slots, so four Pi requests generate concurrently. A
fifth request waits for a free slot.

Long prompts that arrive together prefill one after another. Four cold prompts
of about 212K tokens each returned their first tokens after 52, 108, 159, and
203 seconds. A single cold 212K prompt takes about 36 seconds, and a follow-up
turn that reuses the cached conversation starts in well under a second.

The retained container is the source of truth for its image and launch arguments:

```sh
docker inspect ninfer --format '{{.Config.Image}}'
docker inspect ninfer --format '{{json .Config.Cmd}}'
```

## Validation scope

On 2026-12-10, the same settings passed these checks on a test port before they
became the production profile:

- **Four full windows:** four concurrent requests of about 212K input tokens
  each, with Pi-style full-window output allowances, found 4 of 4 planted facts
  each and decoded together. Each wrote 8,000 to 14,000 tokens.
- **Vision:** two image questions were answered correctly, one of them while a
  212K request was prefilling.
- **Continuation:** a follow-up to a 212K conversation reused 212,363 cached
  tokens and returned its first token in 0.12 seconds.
- **Pi agent tasks:** 21 of 24 small coding and data tasks passed at `xhigh`
  with four running at once; the batch took 140 seconds. The previous two-slot
  profile passed 22 of 24 and took 227 seconds with two at once. Both profiles
  failed the same strict Chinese-formatting task.
- **Memory:** the minimum sampled free GPU memory was **2030 MiB**, and the
  host's available memory stayed above 15 GiB.

Measured speeds, in tokens per second. The two-slot column is the previous
Qwen4 profile (two windows held on the GPU), measured again on the same day:

| Measurement | Four slots (production) | Two slots, KV on GPU | Qwen3.8 profile |
| --- | ---: | ---: | ---: |
| Decode, one request (prose / code / math with thinking) | 203 / 334 / 493 | 289 / 490 / 603 | 117 / 183 / 155 |
| Decode, two requests combined (prose / code / math) | 338 / 523 / 591 | 389 / 556 / 676 | 192 / 296 / 260 |
| Decode, four requests combined (prose / code / math) | 476 / 565 / 596 | not possible | not possible |
| Decode after a 64K prompt | 378 | 435 | 163 |
| Prefill, 64K prompt | 6,260 | 6,488 | 2,751 |

Four slots trade single-request speed for concurrency. A control run isolated
the causes: with two slots, streamed KV alone kept single-request speed but cost
5-13% of the two-request total; the single-request slowdown comes from
`--max-concurrency 4`.

The high-load checks ran for about 10 minutes without errors or restarts. They
do not establish multi-hour reliability, video, or arbitrary image resolutions.
No permanent guard enforces the 1 GiB desktop reserve, so GPU-heavy desktop
applications can fail to allocate memory. Changes to context, concurrency,
speculative decoding, or vision residency need a new fit check.

## Return to a previous profile

The earlier profiles are kept as stopped containers:

- Qwen4 with two slots and all KV on the GPU: faster single requests, about
  1.4 GiB of free GPU memory, and a third request waits.
- Qwen3.8-27B GSQ-RCO IQ3_S, served as `qwen3.8-27b` with a fixed
  474,560-token KV pool and MTP. Clients must then use that model ID again.

When you replace a profile, rename the old container instead of removing it. To
switch back, replace `PREVIOUS_CONTAINER` with the retained container's name:

```sh
docker stop ninfer
docker rename ninfer ninfer-qwen4
docker rename PREVIOUS_CONTAINER ninfer
docker start ninfer
```

See the [upstream serving documentation for the deployed source revision](https://github.com/iamwavecut/ninfer-all/blob/b6d5ef5d8b90d96560b504bfa5b7096215dcc231/docs/serving.md)
for argument semantics.
