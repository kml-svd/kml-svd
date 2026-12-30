"""The answers that a run keeps for each question (vlmcurv.run)."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pytest

from vlmcurv import run


class YesNoAnswers(unittest.TestCase):
    ROWS = [("1", "Yes", "Yes", 1), ("2", "No.", "No", 0), ("3", "1", "Unknown", 0)]

    def write(self, d: str) -> str:
        path = str(Path(d) / "vlm_result_auxmatch.xlsx")
        pd.DataFrame(self.ROWS, columns=["index", "prediction", "extracted", "score"]).to_excel(path, index=False)
        return path

    def test_extracted_and_raw_answers(self):
        with TemporaryDirectory() as d:
            dest = Path(d) / "predictions" / "POPE.json"
            self.assertTrue(run.save_yorn_predictions(self.write(d), {"1": 1, "2": 0, "3": 0}, dest))
            self.assertEqual(json.loads(dest.read_text()), {"1": "YES", "2": "NO", "3": "UNKNOWN"})
            raw = json.loads(dest.with_name("POPE_raw.json").read_text())
            self.assertEqual(raw, {"1": "YES", "2": "NO", "3": "1"})

    def test_answers_of_another_run_are_refused(self):
        with TemporaryDirectory() as d:
            dest = Path(d) / "predictions" / "POPE.json"
            self.assertFalse(run.save_yorn_predictions(self.write(d), {"1": 1, "2": 1, "3": 0}, dest))
            self.assertFalse(dest.exists())


class OpenAnswers(unittest.TestCase):
    def test_scores_and_normalized_answers_of_textvqa(self):
        with TemporaryDirectory() as d:
            path = str(Path(d) / "vlm_result_results.xlsx")
            pd.DataFrame([(7, "nokia", 1.0), (8, "", 0.0), (9, "10 am", 0.3)],
                         columns=["index", "eval_pred", "eval_score"]).to_excel(path, index=False)
            self.assertTrue(run.save_vqa(path, Path(d), "TextVQA_VAL"))
            self.assertEqual(json.loads((Path(d) / "per_question" / "TextVQA_VAL.json").read_text()),
                             {"7": 1.0, "8": 0.0, "9": 0.3})
            self.assertEqual(json.loads((Path(d) / "predictions" / "TextVQA_VAL.json").read_text()),
                             {"7": "NOKIA", "8": "", "9": "10 AM"})


class DirectAnswers(unittest.TestCase):
    def last(self, question: str, choices: bool = False) -> str:
        return run.direct_answer([{"type": "image", "value": "x.png"}, {"type": "text", "value": question}], choices)[-1]["value"]

    def test_the_instruction_follows_the_kind_of_question(self):
        self.assertIn("letter", self.last("Which?", True))
        self.assertIn("letter", self.last("Which? Please select the correct answer from the options above."))
        self.assertEqual(self.last("Is there a dog in the image?"), "Please answer yes or no.")
        vqa = "What brand?\nAnswer the question using a single word or phrase."
        self.assertEqual(self.last(vqa), vqa)


if __name__ == "__main__":
    unittest.main()


def dense_vision_attention():
    """Both classes of vision attention, as transformers defines them."""
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as new
    from transformers.models.qwen2_vl import modeling_qwen2_vl as old
    classes = old.VisionSdpaAttention, new.Qwen2_5_VLVisionSdpaAttention
    for cls in classes:
        cls.forward = getattr(cls.forward, "dense", cls.forward)
    return classes


def test_vision_attention_by_windows_is_the_same_function():
    """Qwen's vision attention with one dense mask and window by window."""
    import torch
    torch.manual_seed(0)
    x, pos = torch.randn(60, 32), (torch.randn(60, 8), torch.randn(60, 8))
    try:
        for cls in dense_vision_attention():
            attn = cls(32, 4)
            for cuts in ([0, 60], [0, 16, 32, 48, 60]):
                dense_vision_attention()
                want = attn(x, torch.tensor(cuts), position_embeddings=pos)
                run.save_vision_memory()                                                                # short images
                assert torch.equal(attn(x, torch.tensor(cuts), position_embeddings=pos), want)
                run.save_vision_memory(longest=10)
                assert torch.allclose(attn(x, torch.tensor(cuts), position_embeddings=pos), want, atol=1e-6)
    finally:
        dense_vision_attention()


def test_generation_is_the_same_when_only_the_last_logits_are_computed():
    """A tiny random Qwen2-VL answers a prompt with an image; the lean version computes one row of logits per step."""
    import torch
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
    torch.manual_seed(0)
    cfg = Qwen2VLConfig(vocab_size=120, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, image_token_id=100, video_token_id=101, vision_start_token_id=102,
                        vision_end_token_id=103, bos_token_id=1, eos_token_id=None, pad_token_id=0,
                        rope_scaling={"type": "mrope", "mrope_section": [2, 2, 2]},
                        vision_config=dict(depth=2, embed_dim=32, hidden_size=48, num_heads=4, mlp_ratio=2, patch_size=14,
                                           spatial_merge_size=2, temporal_patch_size=2))
    model = Qwen2VLForConditionalGeneration(cfg).eval()
    ids = torch.tensor([[5, 102] + [100] * 6 + [103, 7, 8, 9]])
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.randn(24, 3 * 2 * 14 * 14),
                  image_grid_thw=torch.tensor([[1, 4, 6]]))
    rows = []
    count = model.lm_head.register_forward_hook(lambda module, args, out: rows.append(out.shape[1]))
    want = model.generate(**inputs, max_new_tokens=12, do_sample=False)
    assert rows[0] == ids.shape[1]
    rows.clear()
    with run.lean_generation(model, longest=4):
        got = model.generate(**inputs, max_new_tokens=12, do_sample=False)
    count.remove()
    assert torch.equal(got, want) and set(rows) == {1} and len(rows) == 12
    assert not model.lm_head._forward_pre_hooks and not model.visual._forward_pre_hooks


def test_textvqa_can_be_the_first_benchmark_of_a_llava_run(monkeypatch):
    """LSVD's suite for the LLaVA models refuses the benchmarks that it does not name."""
    import types

    import pytest
    from vlmcurv import lsvd, run
    lsvd.setup_paths()
    suite, llava = lsvd.module("utils.vlm_eval_suite"), lsvd.module("utils.eval_utilsdistllava")
    data_utils, utils = lsvd.module("utils.data_utils"), lsvd.module("utils.utils")
    for module, name in ((suite, "evaluate_one_dataset"), (data_utils, "get_loaders"), (llava, "NATIVE_PROMPT_DATASETS")):
        monkeypatch.setattr(module, name, getattr(module, name))                 # put back after the test
    monkeypatch.setattr(data_utils, "get_vlmdata", lambda name, *rest: f"questions of {name}")
    monkeypatch.setattr(utils, "get_dev", lambda: "cpu")
    monkeypatch.setattr(utils, "cleanup_memory", lambda: None)
    monkeypatch.setattr(llava, "evaluator", lambda model, questions, *rest: questions)
    run.support_text_vqa()
    args = types.SimpleNamespace(eval_dataset="TextVQA_VAL", eval_datasets=None, save_path="x/textvqa/y", seed=0, model="m",
                                 hf_token=None)
    model = types.SimpleNamespace(seqlen=2048)
    scores = suite.evaluate_datasets(model, args, None, None, llava_next=False)
    assert scores == {"TextVQA_VAL": "questions of TextVQA_VAL"}
    args.eval_dataset = "VizWiz"
    monkeypatch.setattr(data_utils, "get_loaders", lambda name, **kw: name)
    with pytest.raises(NotImplementedError):
        suite.evaluate_datasets(model, args, None, None, llava_next=False)


def test_a_method_stands_for_its_factors_and_targets():
    base = ["--model", "smolvlm", "--run-dir", "x"]
    a = run.parse(base + ["--method", "kml-svd"])
    b = run.parse(base + ["--factors", "skl", "--targets", "both"])
    assert run.method_config(a) == run.method_config(b) and run.method_config(a).namespace() == "vc-skl2-tboth-rreference-sqa-aligned"
    assert run.method_config(run.parse(base + ["--method", "lsvd"])).released()
    with pytest.raises(SystemExit):
        run.parse(base + ["--method", "k-fac", "--targets", "both"])
