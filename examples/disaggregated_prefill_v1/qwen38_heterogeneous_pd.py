# SPDX-License-Identifier: Apache-2.0
"""Launch one role of the Qwen3.8-Flash-Next 910B -> 950DT PD example."""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["prefill", "decode", "proxy"])
    parser.add_argument("--prefill-host", required=True)
    parser.add_argument("--decode-host", required=True)
    parser.add_argument("--interface", help="Local service network interface")
    parser.add_argument("--devices", help="Role-local, ordered physical NPU IDs")
    parser.add_argument("--model", help="Local weight snapshot or repository for this role")
    parser.add_argument("--revision", help="Revision for this role's weights")
    parser.add_argument("--tokenizer", help="Shared tokenizer snapshot or repository")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--endpoint-dir", help="Local ub_endpoint_npu_<physical ID>.json directory for Host RoCE")
    args = parser.parse_args()
    prefill = args.role == "prefill"
    env = os.environ.copy()
    for key in ("ftp_proxy", "http_proxy", "https_proxy", "FTP_PROXY", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(key, None)
    env["no_proxy"] = env["NO_PROXY"] = f"localhost,127.0.0.1,{args.prefill_host},{args.decode_host}"
    if args.role == "proxy":
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("load_balance_proxy_server_example.py")),
            "--require-remote-prefill",
            "--host",
            "0.0.0.0",
            "--port",
            "8087",
            "--prefiller-hosts",
            args.prefill_host,
            "--prefiller-ports",
            "25568",
            "--decoder-hosts",
            args.decode_host,
            "--decoder-ports",
            "8092",
        ]
        os.execvpe(cmd[0], cmd, env)

    if not args.interface:
        parser.error("--interface is required on model servers")
    import mooncake

    local_ip = args.prefill_host if prefill else args.decode_host
    env.pop("VLLM_PP_LAYER_PARTITION", None)
    env.update(
        VLLM_HOST_IP=local_ip,
        HCCL_IF_IP=local_ip,
        GLOO_SOCKET_IFNAME=args.interface,
        TP_SOCKET_IFNAME=args.interface,
        HCCL_SOCKET_IFNAME=args.interface,
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="3000",
        VLLM_ENGINE_READY_TIMEOUT_S="4800",
        VLLM_USE_MODELSCOPE="True",
        ASCEND_RT_VISIBLE_DEVICES=args.devices or ("0,1,2,3,4,5,6,7" if prefill else "0,1,2,3"),
        HCCL_NPU_SOCKET_PORT_RANGE="61400-61499" if prefill else "61500-61599",
        HCCL_BUFFSIZE="8192",
        LD_LIBRARY_PATH=os.pathsep.join(filter(None, [next(iter(mooncake.__path__)), env.get("LD_LIBRARY_PATH")])),
    )
    additional = {
        "enable_cpu_binding": True,
        "enable_shared_expert_dp": True,
        "enable_flashcomm1": True,
        "enable_fused_mc2": 0,
        "multistream_overlap_shared_expert": True,
        "ascend_compilation_config": {"fuse_norm_quant": False},
    }
    topology = {
        "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 2},
        "decode": {"dp_size": 2, "tp_size": 2},
        "heterogeneous_weights": True,
    }
    if args.endpoint_dir:
        topology["ascend_local_comm_res_path"] = args.endpoint_dir
    int_weights = "Eco-Tech/Qwen3.8-Flash-Next-w4a8"
    model = args.model or (int_weights if prefill else int_weights + "-mxfp")
    cmd = [
        "vllm",
        "serve",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        "25568" if prefill else "8092",
        "--served-model-name",
        "qwen38-flash-next-pd",
        "--trust-remote-code",
        "--tokenizer",
        args.tokenizer or int_weights,
        "--quantization",
        "ascend",
        "--tensor-parallel-size",
        "4" if prefill else "2",
        "--pipeline-parallel-size",
        "2" if prefill else "1",
        "--data-parallel-size",
        "1" if prefill else "2",
        # The same public limit lets every decode continuation fit back on P.
        "--max-model-len",
        "141312",
        "--max-num-seqs",
        "32" if prefill else "64",
        "--max-num-batched-tokens",
        "8192" if prefill else "4096",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--async-scheduling",
        "--enable-expert-parallel",
        "--kv-cache-dtype",
        "bfloat16",
        "--mamba-cache-mode",
        "align",
        "--mamba-ssm-cache-dtype",
        "bfloat16",
        "--engram-config",
        json.dumps({"cpu_offload": True, "dp_shared_memory": not prefill}),
        "--speculative-config",
        json.dumps({"method": "qwen3_5_mtp", "num_speculative_tokens": 3, "enforce_eager": prefill}),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer" if prefill else "kv_consumer",
                "kv_port": 32600 if prefill else 30100,
                "kv_connector_extra_config": topology,
            }
        ),
    ]
    if args.revision:
        cmd.extend(["--revision", args.revision])
    if args.tokenizer_revision:
        cmd.extend(["--tokenizer-revision", args.tokenizer_revision])
    if prefill:
        additional["enable_prefill_mc2"] = True
        cmd.append("--enforce-eager")
    else:
        for key in ("CPLUS_INCLUDE_PATH", "CPATH", "C_INCLUDE_PATH"):
            env.pop(key, None)
        env.update(
            VLLM_VERSION="0.32.0",
            VLLM_RPC_TIMEOUT="3600000",
            HCCL_EXEC_TIMEOUT="204",
            HCCL_CONNECT_TIMEOUT="120",
            PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
            OMP_PROC_BIND="false",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            TASK_QUEUE_ENABLE="1",
            HCCL_OP_EXPANSION_MODE="AIV",
            ASCEND_BUFFER_POOL="0:0",
            HCCL_IF_BASE_PORT="63000",
        )
        additional["enable_mlapo"] = True
        additional["ascend_compilation_config"].update(
            enable_npugraph_ex=True, enable_static_kernel=True, enable_super_kernel=False
        )
        additional["scheduler_config"] = {"recompute_scheduler_enable": True}
        cmd.extend(
            [
                "--api-server-count",
                "1",
                "--data-parallel-address",
                local_ip,
                "--data-parallel-rpc-port",
                "13389",
                "--compilation-config",
                json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"}),
            ]
        )
    cmd.extend(["--additional-config", json.dumps(additional)])
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
