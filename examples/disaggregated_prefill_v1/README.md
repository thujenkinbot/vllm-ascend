# Load balance proxy session affinity

The `load_balance_proxy_server_example.py` proxy can keep a multi-turn
conversation on the same prefill endpoint to reuse its prefix cache. Enable
this optional policy with `--enable-prefill-affinity`:

```bash
python load_balance_proxy_server_example.py \
  --host 0.0.0.0 --port 9000 --workers 2 \
  --prefiller-hosts 127.0.0.1 127.0.0.1 \
  --prefiller-ports 8100 8101 \
  --decoder-hosts 127.0.0.1 127.0.0.1 \
  --decoder-ports 8200 8201 \
  --enable-prefill-affinity
```

Without the flag, the existing load-based scheduling policy remains unchanged.
Decode scheduling remains load based with either policy.

## Conversation identity

When affinity is enabled, the proxy identifies the conversation in this order:

1. The `X-Session-Id` HTTP header, if nonempty. It overrides the forwarded
   request body's `user` field.
2. A nonempty string in the OpenAI-compatible `user` field.
3. The first `user` message and any preceding `system` or `developer` messages.

The model name is included in every identity. The fallback uses canonical JSON,
including structured message content; later messages and sampling parameters
do not affect it. Requests without an identity use load-based scheduling.
For `/v1/completions`, provide an explicit session ID to enable affinity.

Agent clients should send a stable ID for each task, agent branch and sample:

```bash
curl http://localhost:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: run-123:task-456:agent-0:sample-0' \
  -d '{"model":"your-model","messages":[{"role":"user","content":"Fix this bug"}]}'
```

Keep the ID unchanged across tool calls, subsequent turns and request retries.
Use a different ID for independent tasks, branches or samples. Prefer explicit
IDs if the agent compacts history or rewrites its initial instructions. Do not
use one shared `user` value for every conversation: it would pin them all to
one endpoint. Without explicit IDs, identical initial messages and instructions
share an affinity key.

## Routing behavior and limits

The proxy uses SHA256 rendezvous hashing over the conversation key and each
registered prefill `host:port`, selecting the highest score. Register individual
DP rank endpoints to obtain rank-level affinity; a load balancer hiding multiple
ranks behind one endpoint cannot provide this guarantee. Selection is stable
across proxy workers and restarts while the endpoint set is unchanged. Removing
an endpoint remaps only its conversations; adding one may attract conversations
from existing endpoints. Endpoints marked for removal are excluded immediately.
If no eligible prefill endpoints remain, assignment fails.

Affinity does not move a conversation away from a busy prefill endpoint, so it
can trade load balance for cache reuse. It does not reserve cache space or
guarantee hits after eviction, service restart or prompt-prefix changes. Decode
requests still use the existing KV-transfer flow and load-based scheduler.

## Qwen3.8-Flash-Next on 910B Prefill and 950DT Decode

Run the patched vLLM 0.32.0 and vLLM-Ascend 0.32.0rc1 on both hosts, in the
matching A2 and A5 environments. The launcher serves one fixed weight pair as
`qwen38-flash-next-pd`. Prefill uses eight 910Bs (TP4, PP2, DP1, INT W4A8).
Decode uses four 950DTs (TP2, PP1, DP2, MXFP W4A8). Both enable prefix caching,
three-token MTP, asynchronous scheduling, expert parallelism and Engram CPU
offload. Decode uses graph replay and the recompute scheduler. The shared
141312-token context limit lets a preempted decode request fit back on Prefill.

From this directory, run one command on each corresponding host, substituting
the local model snapshots, service interfaces and reachable IPs. Use the same
tokenizer snapshot, chat template and processor configuration on both hosts.
The 950DT Host RoCE example expects one `ub_endpoint_npu_<physical ID>.json`
file per device in the specified directory. On a fabric configured without
endpoint files, omit `--endpoint-dir`. Use `--devices` to select different
physical NPU IDs.

```bash
# 910B host
python qwen38_heterogeneous_pd.py prefill --prefill-host "$P_IP" --decode-host "$D_IP" \
    --interface "$P_IFACE" --model /models/qwen38-int-w4a8 --tokenizer /models/qwen38-tokenizer

# 950DT host (both Decode replicas share the same host IPC namespace)
python qwen38_heterogeneous_pd.py decode --prefill-host "$P_IP" --decode-host "$D_IP" \
    --interface "$D_IFACE" --model /models/qwen38-mxfp-w4a8 --tokenizer /models/qwen38-tokenizer \
    --endpoint-dir /etc/mooncake/950dt

# Proxy host, after both model APIs are ready
python qwen38_heterogeneous_pd.py proxy --prefill-host "$P_IP" --decode-host "$D_IP"
```

The API ports are 25568 (P), 8092 (D) and 8087 (proxy). Allow rank-specific
Mooncake handshake ports starting at 32600 (P) and 30100 (D), the scheduler
ports, and the Transfer Engine RPC endpoints published by the hosts.
Use `VLLM_LOGGING_LEVEL=DEBUG` to inspect the `Mooncake cache owner` records
for the target and MTP layers, group IDs, actual tensor views and page strides.

The launcher sets `kv_connector_extra_config.heterogeneous_weights=true`.
Each D cache belongs to one fixed pair of weight revisions. Start fresh D
instances when either revision changes. For a prompt of N tokens, D reuses
compatible producer history through N−1 and evaluates the last token locally.
For N=1, D starts from an empty cache and acknowledges P. On preemption the
example proxy resumes a single completion or chat generation using the
committed token IDs and remaining budget carried by the patched servers.
