"""CPU inference for the pinned E5-small-v2 ONNX export."""
from pathlib import Path

import numpy as np

from backend.utils.resources import NATIVE_CPU_MEM_ARENA

MODEL_NAME = "intfloat/e5-small-v2"


class E5Model:
    dimension = 384

    def __init__(self, snapshot: Path, threads: int) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = NATIVE_CPU_MEM_ARENA
        weights = snapshot / "onnx/model_qint8_avx512_vnni.onnx"
        self.session = ort.InferenceSession(str(weights), sess_options=options, providers=["CPUExecutionProvider"])

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        tokens = self.tokenizer.encode_batch([prefix + text for text in texts])
        mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
        inputs = {"input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                  "token_type_ids": np.asarray([t.type_ids for t in tokens], dtype=np.int64),
                  "attention_mask": mask}
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        # Average only non-padding tokens; Embedder L2-normalizes every result.
        hidden *= mask[:, :, None].astype(np.float32)
        return hidden.sum(axis=1) / mask.sum(axis=1, keepdims=True, dtype=np.float32)

    def embed(self, batch: list[str], *, batch_size: int) -> np.ndarray:
        return self._encode(batch, "passage: ")

    def query_embed(self, question: str) -> np.ndarray:
        return self._encode([question], "query: ")
