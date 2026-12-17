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

The `ninfer-monitor` user service runs a local copy of the upstream
`tools/monitor/monitor.py` sidecar, based on the deployed build. It listens on
port 8090 on all IPv4 addresses and samples `/stats` and `nvidia-smi` about once
per second. It keeps about six hours of samples in memory; restarting the
monitor clears this chart history but does not affect the request log.

The dashboard shows individual samples for about the last 10 minutes. Older
points show each metric's peak over a 30-second interval. The browser requests
this smaller view at `/api/dashboard`; `/api/samples` still returns the full
history on demand.

Open `http://<host>:8090` for scheduler activity, host KV use, and GPU and RAM
metrics. The production container writes request events to
`~/.local/share/ninfer-monitor/request-logs/requests.jsonl` on the host. It rotates
the log at 32 MiB and retains four rotated files. The monitor's `--jsonl` option
reads the log for per-request throughput, time to first token, processing time,
and DFlash2 acceptance. Device KV occupancy stays empty because this profile
reports no device KV page-group capacity.

The dashboard has no authentication. Anyone who can reach port 8090 can see
recent request timings, token counts, and error messages.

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
| Image | `ghcr.io/iamwavecut/ninfer-all:cuda13.4-7391f30b8ce9` (build `2026-12-17.2+7391f30`) |
| Model ID | `qwen4-35b-a3b` |
| Per-request context | `524288` tokens (512K) |
| KV capacity | `2097152` tokens: four full 512K windows, allocated at startup |
| Active generation requests | `4`; further requests wait |
| Sparse-attention KV | `--kv-resident 32768`: each window's KV in pinned host memory (11200 MiB in total), 700 MiB of blocks on the GPU |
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
allocates the KV for all four 512K windows when it starts, and GPU memory stays
flat under load. About 1.2 GiB of GPU memory remains free with a light i3
desktop.

If the four windows don't fit when the server starts, for example because the
desktop holds more GPU memory, the engine logs a warning and starts with one
context pool that the four requests share. A request then reserves its input
plus its output allowance and waits in the queue while those pages are not
free.

The sparse-attention layers read only the blocks their indexer selects, so most
of each window's KV stays in pinned host memory and the GPU caches the blocks a
step reads. This lets four full windows fit beside the experts. Pinned memory
can't be swapped or reclaimed: the server holds about 14.8 GiB of host RAM in
total.

Input, image tokens, reasoning, and generated text share the context window.
512K is not an additional output allowance. The server has no fixed 16K output
cap; clients can impose their own limits. The configured Pi client caps the
output allowance at 65,536 tokens (`maxTokens`) and otherwise uses the room left
in the window after its input estimate and a safety margin.

### Concurrent requests

The server holds a full 512K window for each of its four generation slots, so
four Pi requests generate concurrently. A fifth request waits for a free slot.
The 64K output cap matters only if the server starts with the shared context
pool: each request then reserves its input plus 64K instead of nearly the
whole window, so four sessions still fit unless together they need more than
the pool holds.

Long prompts that arrive together prefill one after another. Four cold prompts
of about 212K tokens each returned their first tokens after 51, 104, 149, and
194 seconds. A single cold prompt of about 500K tokens takes about 93 seconds,
and a follow-up turn that reuses the cached conversation starts in well under a
second.

The retained container is the source of truth for its image and launch arguments:

```sh
docker inspect ninfer --format '{{.Config.Image}}'
docker inspect ninfer --format '{{json .Config.Cmd}}'
```

## Validation scope

On 2026-12-17, the same settings passed these checks on a test port before they
became the production profile. Output allowances were capped at 65,536 tokens,
as the Pi client does:

- **Four long prompts:** four concurrent requests of about 212K input tokens
  each found 4 of 4 planted facts each and decoded together. Each wrote 12,000
  to 15,000 tokens.
- **One 500K prompt:** a request of 500,654 input tokens found 4 of 4 planted
  facts and decoded at 235 tokens per second.
- **Vision:** two image questions were answered correctly, one of them while a
  212K request was prefilling.
- **Continuation:** a follow-up to a 500K conversation reused 500,544 cached
  tokens and returned its first token in 0.18 seconds.
- **Pi agent tasks:** 21 of 24 small coding and data tasks passed at `xhigh`
  with four running at once, as in the previous 224K profile. The batch took
  205 seconds instead of 140: the model wrote 57% more tokens in this run, while
  per-request decode speed and time to first token were unchanged. One run does
  not show whether the longer output is sampling variance or a change in the
  new build. Both profiles failed the same strict Chinese-formatting task.
- **Memory:** the minimum sampled free GPU memory was **1156 MiB**, and the
  host's available memory stayed above 8.3 GiB.

Measured speeds, in tokens per second. The 224K column is the previous
production profile on build `2026-12-07.9+b6d5ef5`, measured on 2026-12-10:

| Measurement | 512K (production) | 224K, previous build | Qwen3.8 profile |
| --- | ---: | ---: | ---: |
| Decode, one request (prose / code / math with thinking) | 187 / 342 / 484 | 203 / 334 / 493 | 117 / 183 / 155 |
| Decode, two requests combined (prose / code / math) | 359 / 581 / 642 | 338 / 523 / 591 | 192 / 296 / 260 |
| Decode, four requests combined (prose / code / math) | 521 / 652 / 676 | 476 / 565 / 596 | not possible |
| Decode after a 64K prompt | 351 | 378 | 163 |
| Prefill, 64K prompt | 6,356 | 6,260 | 2,751 |

Each cell is one run. Four slots trade single-request speed for concurrency: a
two-slot profile with all KV on the GPU decoded single requests at 289 / 490 /
603 tokens per second.

The high-load checks ran for about 15 minutes without errors or restarts. They
do not establish multi-hour reliability, video, or arbitrary image resolutions.
No permanent guard keeps GPU memory free for the desktop. With about 1.2 GiB
free, GPU-heavy desktop applications can fail to allocate memory. Changes to context, concurrency,
speculative decoding, or vision residency need a new fit check.

## Return to a previous profile

The earlier profiles are kept as stopped containers:

- Qwen4 with four 224K slots on build `2026-12-07.9+b6d5ef5`
  (`ninfer-qwen4-4x224k-20261217`): about 2.0 GiB of free GPU memory. Clients
  must use a context window of 229,376 tokens again.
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

See the [upstream serving documentation for the deployed source revision](https://github.com/iamwavecut/ninfer-all/blob/7391f30b8ce91202c16554c5602c87a50062eeeb/docs/serving.md)
for argument semantics.
