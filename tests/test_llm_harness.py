import math
import sys
import types
import unittest
from unittest import mock

import torch

from usuitrack import UsuiTrack

from experiments.llm_train import BackwardMemoryTrace, DEFAULT_LORA_ALPHA, DEFAULT_LORA_RANK, DEFAULT_MODEL, DEFAULT_MODEL_REVISION, DEFAULT_SOURCE_HF_DATASET, build_parser, build_usuitrack_param_groups, evaluate_loss, install_packed_isolation, install_state_matched_lora, maybe_compile_training_model, packed_text_limit, partition_usuitrack_params, prepare_for_training, select_trainable_params, split_micro_batches, validate_gradient_release_contract, validate_lora_optimizer_state_dtype, wandb_log
from experiments.llm_train import DEFAULT_FALLBACK_BETAS, DEFAULT_FALLBACK_GRAD_CLIP_NORM, apply_lr_schedule, cce_causal_lm_loss, full_lm_examples, gradient_norm_statistics, is_degenerate_loop, make_packed_batches, make_right_padded_batches, make_synth_packed_batches, masked_prefix_and_body, measure_weight_reads, parquet_table_to_texts, pop_optimizer_diagnostics, synth_masked_examples, train_step


def assert_param_membership(test_case, param, params, expected: bool) -> None:
    present = any(candidate is param for candidate in params)
    if expected:
        test_case.assertTrue(present)
    else:
        test_case.assertFalse(present)


class TinyTopology(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8, 4)
        self.linear = torch.nn.Linear(4, 4)
        self.norm = torch.nn.LayerNorm(4)
        self.conv = torch.nn.Conv1d(1, 2, 3)
        self.lm_head = torch.nn.Linear(4, 8, bias=False)


class Lfm2Model(torch.nn.Module):
    def __init__(self, layers: int = 2):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(layers)])


class TinyLfmForCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Lfm2Model()


class LlmHarnessParamScopeTest(unittest.TestCase):
    def test_compile_training_model_compiles_layers_in_place_only(self):
        model = TinyLfmForCausalLM()
        compiled = []

        def record_compile(layer, *args, **kwargs):
            compiled.append(layer)

        with mock.patch.object(torch.nn.Module, "compile", autospec=True, side_effect=record_compile):
            returned = maybe_compile_training_model(model, True)

        self.assertIs(returned, model)
        self.assertEqual(compiled, list(model.model.layers))
        self.assertEqual(model.model._usuitrack_compiled_layer_count, 2)

    def test_compile_training_model_disabled_leaves_layers_eager(self):
        model = TinyLfmForCausalLM()

        self.assertIs(maybe_compile_training_model(model, False), model)
        self.assertFalse(hasattr(model.model, "_usuitrack_compiled_layer_count"))

    def test_usuitrack_partition_leaves_only_matrices_in_matrix_optimizer(self):
        model = TinyTopology()
        named = [(name, param) for name, param in model.named_parameters()]

        matrix, fallback = partition_usuitrack_params(named)

        self.assertTrue(matrix)
        self.assertTrue(fallback)
        self.assertTrue(all(param.ndim == 2 for _name, param in matrix))
        self.assertTrue(all(param.ndim != 2 for _name, param in fallback))
        self.assertEqual({id(param) for _name, param in named}, {id(param) for _name, param in matrix + fallback})

    def test_state_matched_lora_targets_selected_matrices_and_keeps_bf16_adam_state(self):
        model = TinyTopology().to(dtype=torch.bfloat16)
        adapter_named, fallback_named, stats = install_state_matched_lora(
            model, "broad-no-embeddings", DEFAULT_LORA_RANK, DEFAULT_LORA_ALPHA
        )

        self.assertEqual(len(adapter_named), 2)
        self.assertEqual(sum(param.numel() for _name, param in adapter_named), DEFAULT_LORA_RANK * 8)
        self.assertTrue(all(param.dtype == torch.bfloat16 and param.requires_grad for _name, param in adapter_named))
        self.assertFalse(model.linear.base_layer.weight.requires_grad)
        self.assertTrue(fallback_named)
        self.assertTrue(all(param.requires_grad for _name, param in fallback_named))
        self.assertEqual(stats["selected_matrix_tensors"], 1)

        optimizer = torch.optim.AdamW(
            [param for _name, param in adapter_named],
            lr=2e-4,
            betas=(0.9, 0.99),
            eps=1e-8,
            weight_decay=0.0,
            foreach=False,
        )
        for _name, param in adapter_named:
            param.grad = torch.randn_like(param)
        optimizer.step()
        validate_lora_optimizer_state_dtype(optimizer, torch.bfloat16)
        self.assertTrue(all(state["exp_avg"].dtype == torch.bfloat16 for state in optimizer.state.values()))
        self.assertTrue(all(state["exp_avg_sq"].dtype == torch.bfloat16 for state in optimizer.state.values()))

    def test_backward_memory_trace_brackets_registered_preparation_hook(self):
        param = torch.nn.Parameter(torch.randn(3, 2))
        trace = BackwardMemoryTrace(torch.device("cpu"))
        trace.install_before([("weight", param)])
        middle = param.register_post_accumulate_grad_hook(lambda completed: setattr(completed, "grad", None))
        trace.install_after([("weight", param)])

        trace.start()
        param.square().sum().backward()
        trace.stop()

        self.assertEqual([event["phase"] for event in trace.events], ["before_prepare", "after_prepare"])
        self.assertTrue(trace.events[0]["grad_present"])
        self.assertFalse(trace.events[1]["grad_present"])
        self.assertGreater(trace.events[0]["grad_bytes"], 0)
        self.assertEqual(trace.events[1]["grad_bytes"], 0)
        self.assertEqual(trace.summary()["memory_trace_event_count"], 2)
        middle.remove()
        trace.close()

    def test_gradient_norm_statistics_describe_the_per_tensor_population(self):
        first = torch.nn.Parameter(torch.zeros(2))
        second = torch.nn.Parameter(torch.zeros(1))
        first.grad = torch.tensor([3.0, 4.0])
        second.grad = torch.tensor([10.0])

        global_norm, median = gradient_norm_statistics([first, second])

        torch.testing.assert_close(global_norm, torch.tensor(125.0).sqrt())
        torch.testing.assert_close(median, torch.tensor(5.0))

    def test_wandb_omits_unavailable_metrics_but_preserves_numeric_nan(self):
        class Run:
            def __init__(self):
                self.calls = []

            def log(self, data, *, step):
                self.calls.append((data, step))

        run = Run()
        wandb_log(run, {"eval/target_loss": 1.0, "eval/source_loss": None, "usui/numeric_problem": float("nan")}, step=10)

        self.assertEqual(len(run.calls), 1)
        data, step = run.calls[0]
        self.assertEqual(step, 10)
        self.assertEqual(data["eval/target_loss"], 1.0)
        self.assertNotIn("eval/source_loss", data)
        self.assertTrue(math.isnan(data["usui/numeric_problem"]))

    def test_pop_optimizer_diagnostics_prefixes_fleet_reads_under_usui(self):
        class Opt:
            def pop_diagnostics(self):
                return {"transport_speed": 0.07, "grad_moment_cosine/q_proj": 0.1}

        self.assertEqual(
            pop_optimizer_diagnostics(Opt()),
            {"usui/transport_speed": 0.07, "grad_moment_cosine/q_proj": 0.1},
        )

    def test_cli_defaults_encode_current_baseline(self):
        args = build_parser().parse_args([])

        self.assertEqual(args.model, DEFAULT_MODEL)
        self.assertEqual(args.model_revision, DEFAULT_MODEL_REVISION)
        self.assertEqual(args.param_scope, "broad-no-embeddings")
        self.assertEqual(args.seq_len, 1024)
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.batching, "synth_right_padded_no_mask")
        self.assertEqual(args.max_steps, 500)
        self.assertEqual(args.retention_hf_dataset, DEFAULT_SOURCE_HF_DATASET)
        self.assertEqual(args.rank_fraction, 0.05)
        self.assertEqual(args.usuitrack_lr, 4e-5)
        self.assertEqual(args.fallback_lr, 1e-4)
        self.assertEqual(args.fallback_grad_clip_norm, 10.0)
        self.assertEqual(DEFAULT_FALLBACK_BETAS, (0.95, 0.95))
        self.assertEqual(DEFAULT_FALLBACK_GRAD_CLIP_NORM, 10.0)
        self.assertEqual(args.lora_rank, 44)
        self.assertEqual(args.lora_alpha, 44)
        self.assertEqual(args.lora_lr, 2e-4)
        self.assertEqual(args.lora_grad_clip_norm, 1.0)
        self.assertEqual(args.lr_warmup_steps, 50)
        self.assertEqual(args.lr_final_ratio, 1.0)
        self.assertEqual(args.lr_decay, "cosine")
        self.assertEqual(args.beta, 0.95)
        self.assertEqual(args.role_reads, [])
        self.assertTrue(args.basis_lag_diagnostic)
        self.assertFalse(build_parser().parse_args(["--no-basis-lag-diagnostic"]).basis_lag_diagnostic)
        self.assertEqual(args.basis_lag_interval, 10)
        self.assertEqual(args.val_blocks, 8)
        self.assertEqual(args.retention_val_blocks, 8)
        self.assertEqual(args.wandb_log_every, 25)
        self.assertEqual(args.eval_every, 100)
        self.assertTrue(args.molegrad)
        self.assertFalse(build_parser().parse_args(["--no-molegrad"]).molegrad)
        self.assertEqual(args.attn_implementation, "sdpa")
        self.assertTrue(args.activation_checkpointing)
        self.assertTrue(args.torch_compile)
        self.assertFalse(build_parser().parse_args(["--no-torch-compile"]).torch_compile)
        self.assertFalse(args.skip_validation)
        self.assertTrue(args.release_matrix_grads)
        self.assertFalse(build_parser().parse_args(["--no-release-matrix-grads"]).release_matrix_grads)
        self.assertFalse(args.trace_backward_memory)
        self.assertFalse(hasattr(args, "shadow_target_probe"))

    def test_lr_schedule_warms_up_then_decays_linearly_to_the_final_ratio(self):
        param = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([param], lr=1.0)

        def lr_at(step, final_ratio=0.2, decay="linear"):
            apply_lr_schedule(optimizer, [1e-4], step, 50, 1050, final_ratio, decay)
            return optimizer.param_groups[0]["lr"]

        self.assertAlmostEqual(lr_at(25), 5e-5)
        self.assertAlmostEqual(lr_at(50), 1e-4)
        self.assertAlmostEqual(lr_at(550), 6e-5)
        self.assertAlmostEqual(lr_at(1050), 2e-5)
        self.assertAlmostEqual(lr_at(1050, final_ratio=1.0), 1e-4)
        self.assertAlmostEqual(lr_at(25, decay="cosine"), 5e-5)
        self.assertAlmostEqual(lr_at(550, decay="cosine"), 6e-5)
        self.assertAlmostEqual(lr_at(300, decay="cosine"), 2e-5 + 8e-5 * 0.5 * (1 + math.cos(math.pi / 4)))
        self.assertAlmostEqual(lr_at(1050, decay="cosine"), 2e-5)

    def test_gradient_release_accepts_accumulation_with_or_without_molegrad(self):
        validate_gradient_release_contract(build_parser().parse_args([]))
        validate_gradient_release_contract(build_parser().parse_args(["--no-release-matrix-grads", "--grad-accum-steps", "2"]))
        validate_gradient_release_contract(build_parser().parse_args(["--grad-accum-steps", "2"]))
        validate_gradient_release_contract(build_parser().parse_args(["--no-molegrad", "--grad-accum-steps", "2"]))

    def test_gradient_statistics_include_released_matrix_norms(self):
        live = torch.nn.Parameter(torch.zeros(3))
        live.grad = torch.tensor([3.0, 4.0, 0.0])
        total, median = gradient_norm_statistics([live], (torch.tensor(12.0),))

        self.assertEqual(float(total), 13.0)
        self.assertEqual(float(median), 5.0)

    def test_cli_has_no_loss_or_padding_option_garden(self):
        option_strings = {option for action in build_parser()._actions for option in action.option_strings}

        self.assertNotIn("--loss-impl", option_strings)
        self.assertNotIn("--chunked-lm-loss-tokens", option_strings)
        self.assertNotIn("--pad-to-max-length", option_strings)
        self.assertNotIn("--val-texts", option_strings)
        self.assertNotIn("--retention-val-texts", option_strings)
        self.assertNotIn("--print-shape-summary", option_strings)
        self.assertNotIn("--log-grad-norm", option_strings)
        self.assertNotIn("--log-norms", option_strings)

    def test_packed_text_limit_scales_with_requested_tokens(self):
        self.assertEqual(packed_text_limit(blocks=1, batch_size=1, seq_len=128), 16)
        self.assertEqual(packed_text_limit(blocks=4, batch_size=2, seq_len=1024), 16)
        self.assertEqual(packed_text_limit(blocks=200, batch_size=4, seq_len=1024), 1600)

    def test_broad_no_embeddings_includes_fallback_topology_without_embeddings_or_head(self):
        model = TinyTopology()

        trainable, stats = select_trainable_params(model, "broad-no-embeddings")

        assert_param_membership(self, model.linear.weight, trainable, True)
        assert_param_membership(self, model.linear.bias, trainable, True)
        assert_param_membership(self, model.norm.weight, trainable, True)
        assert_param_membership(self, model.norm.bias, trainable, True)
        assert_param_membership(self, model.conv.weight, trainable, True)
        assert_param_membership(self, model.embed_tokens.weight, trainable, False)
        assert_param_membership(self, model.lm_head.weight, trainable, False)
        self.assertGreater(stats["selected_matrix_params"], 0)
        self.assertGreater(stats["selected_fallback_params"], 0)
        self.assertGreater(stats["excluded_embedding_params"], 0)

    def test_matrices_no_embeddings_still_excludes_fallback_topology(self):
        model = TinyTopology()

        trainable, stats = select_trainable_params(model, "matrices-no-embeddings")

        assert_param_membership(self, model.linear.weight, trainable, True)
        assert_param_membership(self, model.linear.bias, trainable, False)
        assert_param_membership(self, model.norm.weight, trainable, False)
        assert_param_membership(self, model.conv.weight, trainable, False)
        assert_param_membership(self, model.embed_tokens.weight, trainable, False)
        self.assertEqual(stats["selected_fallback_params"], 0)
        self.assertGreater(stats["excluded_3d_params"], 0)

    def test_every_matrix_goes_to_one_group_on_the_release_side(self):
        up = torch.nn.Parameter(torch.randn(16, 4))
        down = torch.nn.Parameter(torch.randn(4, 16))
        named = [("model.layers.0.mlp.up_proj.weight", up), ("model.layers.0.mlp.down_proj.weight", down)]

        groups, stats = build_usuitrack_param_groups(named, rank_fraction=0.5)

        self.assertEqual(len(groups), 1)
        self.assertEqual([id(param) for param in groups[0]["params"]], [id(up), id(down)])
        self.assertNotIn("side", groups[0])
        self.assertEqual(UsuiTrack(groups).param_groups[0]["side"], "right")
        self.assertEqual(stats, {"effective_rank_min": 4, "effective_rank_max": 4})

    def test_training_model_checkpoints_its_decoder_layers(self):
        from transformers import Lfm2Config, Lfm2ForCausalLM

        config = Lfm2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=1, layer_types=["full_attention"] * 2)
        model = Lfm2ForCausalLM(config).eval()
        prepare_for_training(model, activation_checkpointing=True)
        # Forward hooks do not fire on the recompute; the forward itself does.
        forwards = [mock.patch.object(layer, "forward", wraps=layer.forward) for layer in model.model.layers]
        counters = [patch.start() for patch in forwards]
        self.addCleanup(mock.patch.stopall)

        model(torch.randint(0, 32, (1, 8))).logits.sum().backward()

        self.assertEqual([counter.call_count for counter in counters], [2, 2])

    def test_a_narrow_matrix_reports_its_full_space_as_its_rank(self):
        first = torch.nn.Parameter(torch.randn(16, 4))
        second = torch.nn.Parameter(torch.randn(16, 4))
        named = [("a.up_proj.weight", first), ("b.up_proj.weight", second)]

        groups, stats = build_usuitrack_param_groups(named, rank_fraction=1.0)

        self.assertEqual(stats["effective_rank_min"], 4)
        self.assertEqual(stats["effective_rank_max"], 4)
        self.assertTrue(all(group["rank_fraction"] == 1.0 for group in groups))

    def test_rank_fraction_must_be_positive(self):
        named = [("a.up_proj.weight", torch.nn.Parameter(torch.randn(16, 4)))]

        with self.assertRaises(ValueError):
            build_usuitrack_param_groups(named, rank_fraction=0)

    def test_packed_batches_omit_attention_mask_for_sdpa_flash_path(self):
        class TokenizerStub:
            eos_token_id = 99

            def __call__(self, text, add_special_tokens):
                if add_special_tokens:
                    raise AssertionError("tokenizer stub called with unexpected kwargs")
                token_ids = [ord(char) % 10 for char in text]
                return {"input_ids": token_ids}

        batches = make_packed_batches(TokenizerStub(), ["abc", "def"], torch.device("cpu"), batch_size=2, seq_len=3, min_batches=1)

        self.assertEqual(len(batches), 1)
        self.assertIn("input_ids", batches[0])
        self.assertIn("labels", batches[0])
        self.assertNotIn("attention_mask", batches[0])
        self.assertTrue(torch.equal(batches[0]["input_ids"], batches[0]["labels"]))
        self.assertTrue((batches[0]["input_ids"] == 99).any())

    def test_right_padded_synth_batches_mask_context_without_attention_mask(self):
        class TokenizerStub:
            bos_token_id = 11
            eos_token_id = 99
            pad_token_id = 0

            vocab = {"Q": 1, "\n": 2, "-": 3, "A": 4, "B": 5}

            def __call__(self, text, add_special_tokens):
                if add_special_tokens:
                    raise AssertionError("tokenizer stub called with unexpected kwargs")
                return {"input_ids": [self.vocab[char] for char in text]}

        examples = synth_masked_examples(["Q\n\nAB"])
        batches = make_right_padded_batches(TokenizerStub(), examples, torch.device("cpu"), batch_size=1, seq_len=10, min_batches=1)

        self.assertNotIn("attention_mask", batches[0])
        self.assertTrue(torch.equal(batches[0]["input_ids"], torch.tensor([[11, 1, 2, 3, 3, 3, 2, 4, 5, 99]])))
        self.assertTrue(torch.equal(batches[0]["labels"], torch.tensor([[-100, -100, -100, -100, -100, -100, -100, 4, 5, 99]])))

    def test_synth_parquet_preserves_multi_paragraph_query_boundary(self):
        import pyarrow as pa

        table = pa.table(
            {
                "query": ["Para 1.\n\nPara 2.", "Single para", "Orphan\n\nquery"],
                "synthetic_reasoning": ["Step 1.", None, None],
                "synthetic_answer": ["Ans 1.", "Ans 2.", ""],
            }
        )

        texts = parquet_table_to_texts(table, "synth")

        self.assertEqual(len(texts), 2)
        prefix0, body0 = masked_prefix_and_body(texts[0])
        self.assertEqual(prefix0, "Para 1.\n\nPara 2.\n---\n")
        self.assertEqual(body0, "Step 1.\n\nAns 1.")
        prefix1, body1 = masked_prefix_and_body(texts[1])
        self.assertEqual(prefix1, "Single para\n---\n")
        self.assertEqual(body1, "Ans 2.")

    def test_is_degenerate_loop_catches_loops_without_false_positives(self):
        self.assertFalse(is_degenerate_loop("short text " * 20))
        self.assertTrue(is_degenerate_loop("intro text. " + ("coastal " * 400)))
        poem = "We count the ways a root declares its kin. Each edge a label, each label an edge. "
        self.assertTrue(is_degenerate_loop("Opening.\n" + (poem * 25) + "\nFinal answer: 42."))
        indented = "\n".join(f"{' ' * 80}word_{i}_alpha_{i * 7}_beta_{i * 13}" for i in range(60))
        self.assertFalse(is_degenerate_loop(indented))

    def test_train_step_clips_fallback_grads_after_logging_raw_norm(self):
        def linear_cross_entropy(e, c, targets, shift=False, reduction="mean", ignore_index=-100):
            if shift:
                e = e[:, :-1, :]
                targets = targets[:, 1:]
            logits = e @ c.T
            return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=ignore_index, reduction=reduction)

        class Base(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(8, 4)
                self.scale = torch.nn.Parameter(torch.ones(4) * 50.0)

            def forward(self, input_ids, use_cache=False):
                return types.SimpleNamespace(last_hidden_state=self.embed(input_ids) * self.scale)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Base()
                self.lm_head = torch.nn.Linear(4, 8, bias=False)

        torch.manual_seed(0)
        model = Model()
        fb_param = model.model.scale
        mat_params = [model.model.embed.weight, model.lm_head.weight]
        batch = {"input_ids": torch.randint(0, 8, (2, 6)), "labels": torch.randint(0, 8, (2, 6))}
        seen_norms = []

        class RecordingOpt(torch.optim.SGD):
            def step(self, closure=None):
                seen_norms.append(fb_param.grad.norm().item())
                return super().step(closure)

        fake_module = types.ModuleType("cut_cross_entropy")
        fake_module.linear_cross_entropy = linear_cross_entropy
        previous = sys.modules.get("cut_cross_entropy")
        sys.modules["cut_cross_entropy"] = fake_module
        try:
            res = train_step(
                model,
                torch.optim.SGD(mat_params, lr=0.0),
                mat_params + [fb_param],
                [batch],
                0,
                1,
                collect_norms=True,
                fallback_optimizer=RecordingOpt([fb_param], lr=0.01),
                fallback_params=[fb_param],
                fallback_clip_norm=0.05,
            )
        finally:
            if previous is None:
                sys.modules.pop("cut_cross_entropy", None)
            else:
                sys.modules["cut_cross_entropy"] = previous
        self.assertGreater(float(res["grad_norm"]), 0.05)
        self.assertAlmostEqual(seen_norms[0], 0.05, places=5)

    def test_cce_causal_lm_loss_uses_hidden_states_without_full_logits(self):
        captured = {}

        def fake_linear_cross_entropy(hidden_states, weight, targets, ignore_index, shift, reduction):
            captured["hidden_states"] = hidden_states
            captured["weight"] = weight
            captured["targets"] = targets
            captured["ignore_index"] = ignore_index
            captured["shift"] = shift
            return hidden_states.sum() * 0.0

        fake_module = types.ModuleType("cut_cross_entropy")
        fake_module.linear_cross_entropy = fake_linear_cross_entropy
        previous = sys.modules.get("cut_cross_entropy")
        sys.modules["cut_cross_entropy"] = fake_module
        try:
            class BaseStub(torch.nn.Module):
                def forward(self, input_ids, use_cache=False):
                    if use_cache:
                        raise AssertionError("base stub received unexpected cache flag")
                    hidden = torch.arange(24, dtype=torch.float32).view(1, 3, 8)
                    return types.SimpleNamespace(last_hidden_state=hidden)

            class ModelStub(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model = BaseStub()
                    self.lm_head = torch.nn.Linear(8, 4, bias=False)

            model = types.SimpleNamespace(_orig_mod=ModelStub())
            batch = {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "labels": torch.tensor([[-100, 2, 3]]),
            }

            loss = cce_causal_lm_loss(model, batch)
        finally:
            if previous is None:
                sys.modules.pop("cut_cross_entropy", None)
            else:
                sys.modules["cut_cross_entropy"] = previous

        self.assertEqual(loss.shape, torch.Size([]))
        self.assertEqual(captured["ignore_index"], -100)
        self.assertTrue(captured["shift"])
        self.assertTrue(torch.equal(captured["targets"], torch.tensor([[-100, 2, 3]])))

    def test_accumulation_splits_the_step_and_weighs_every_token_the_same(self):
        def linear_cross_entropy(hidden_states, weight, targets, ignore_index, shift, reduction):
            logits = (hidden_states[:, :-1] @ weight.mT).flatten(0, 1)
            return torch.nn.functional.cross_entropy(logits, targets[:, 1:].flatten(), ignore_index=ignore_index, reduction=reduction)

        class Base(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(11, 8)

            def forward(self, input_ids, use_cache=False):
                return types.SimpleNamespace(last_hidden_state=self.embed(input_ids))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Base()
                self.lm_head = torch.nn.Linear(8, 11, bias=False)

        input_ids = torch.randint(0, 11, (4, 6), generator=torch.Generator().manual_seed(0))
        labels = input_ids.clone()
        labels[:2, :5] = -100  # the first micro-batch supervises 2 tokens, the second 10
        batch = {"input_ids": input_ids, "labels": labels}

        def stepped(grad_accum_steps):
            torch.manual_seed(0)
            model = Model()
            params = list(model.parameters())
            train_step(model, torch.optim.SGD(params, lr=1.0), params, [batch], 0, grad_accum_steps, collect_norms=False)
            return params

        fake_module = types.ModuleType("cut_cross_entropy")
        fake_module.linear_cross_entropy = linear_cross_entropy
        previous = sys.modules.get("cut_cross_entropy")
        sys.modules["cut_cross_entropy"] = fake_module
        try:
            whole_params, split_params = stepped(1), stepped(2)
        finally:
            if previous is None:
                sys.modules.pop("cut_cross_entropy", None)
            else:
                sys.modules["cut_cross_entropy"] = previous
        for whole, split in zip(whole_params, split_params, strict=True):
            torch.testing.assert_close(whole, split)

    def test_wsd_schedule_warms_holds_and_decays(self):
        p = torch.nn.Parameter(torch.zeros(2, 2))
        opt = torch.optim.SGD([p], lr=1.0)
        for step, expected in [(1, 0.01), (100, 1.0), (500, 1.0), (900, 1.0), (950, 0.5), (1000, 0.0)]:
            scale = apply_lr_schedule(opt, [1.0], optimizer_step=step, warmup_steps=100, total_steps=1000, final_ratio=0.0, decay="linear", decay_steps=100)
            self.assertAlmostEqual(scale, expected, places=6)
            self.assertAlmostEqual(opt.param_groups[0]["lr"], expected, places=6)

    def test_synth_packed_batches_preserve_boundaries_mask_doc_starts_and_isolate_tail_pad(self):
        class TokenizerStub:
            bos_token_id = None
            eos_token_id = 99
            pad_token_id = 0
            vocab = {"Q": 1, "\n": 2, "-": 3, "A": 4, "B": 5, "C": 6, "D": 7}

            def __call__(self, text, add_special_tokens):
                if add_special_tokens:
                    raise AssertionError("tokenizer stub called with unexpected kwargs")
                return {"input_ids": [self.vocab[char] for char in text]}

        # Unmasked source docs (no BOS): every doc's first token must still be masked (-100)
        # so causal shift never supervises prev_EOS -> next_tok0.
        examples = full_lm_examples(["AB", "CD", "ABC"])
        batches = make_synth_packed_batches(
            TokenizerStub(), examples, torch.device("cpu"), batch_size=2, seq_len=6, min_batches=1, grad_accum_steps=1, window=2
        )
        self.assertEqual(len(batches), 1)
        batch = batches[0]
        self.assertEqual(tuple(batch["input_ids"].shape), (1, 12))
        self.assertEqual(batch["real_tokens"], 10)  # (2+1) + (2+1) + (3+1)
        self.assertEqual(batch["num_docs"], 3)
        self.assertEqual(batch["cu_seqlens"][0].tolist(), [0, 3, 6, 10, 12])
        self.assertEqual(batch["cu_seqlens_cpu"][0].tolist(), [0, 3, 6, 10, 12])
        self.assertEqual(batch["position_ids"][0].tolist(), [0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 0, 1])
        # Doc starts at 0, 3, 6 and tail pad at 10, 11 must all be -100.
        self.assertEqual(batch["labels"][0].tolist(), [-100, 5, 99, -100, 7, 99, -100, 5, 6, 99, -100, -100])
        # Tail pad tokens use pad_token_id.
        self.assertEqual(batch["input_ids"][0, 10:].tolist(), [0, 0])

        # Online BFD tightest-fit + FIFO emission + grad_accum_steps=2 split.
        # micro_tokens = 2*6 // 2 = 6. Docs: len 4 ("ABC"+eos), len 5 ("ABCD"+eos), len 2 ("A"+eos).
        # Bin 0 gets len 4 (rem 2), bin 1 gets len 5 (rem 1), then len 2 fits bin 0 (rem 0) -> bin 0 emitted first!
        bfd_batches = make_synth_packed_batches(
            TokenizerStub(),
            full_lm_examples(["ABC", "ABCD", "A"]),
            torch.device("cpu"),
            batch_size=2,
            seq_len=6,
            min_batches=1,
            grad_accum_steps=2,
            window=2,
        )
        micros = split_micro_batches(bfd_batches[0], grad_accum_steps=2)
        self.assertEqual(len(micros), 2)
        self.assertEqual(micros[0]["cu_seqlens"].tolist(), [0, 4, 6])
        self.assertEqual(micros[1]["cu_seqlens"].tolist(), [0, 5, 6])

    def test_install_packed_isolation_rejects_unsupported_model(self):
        model = TinyLfmForCausalLM()
        install_packed_isolation(model, "synth_right_padded_no_mask")  # no-op
        with self.assertRaisesRegex(RuntimeError, "verified zero-leakage document isolation"):
            install_packed_isolation(model, "synth_packed")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_olmicro_synth_packed_matches_solo_forward_and_backward(self):
        from cut_cross_entropy import linear_cross_entropy
        from transformers import AutoModelForCausalLM

        device = torch.device("cuda")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                DEFAULT_MODEL,
                revision=DEFAULT_MODEL_REVISION,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                local_files_only=True,
            ).to(device)
        except OSError:
            self.skipTest("cached olmicro-275m-base not available locally")

        prepare_for_training(model, activation_checkpointing=True)
        install_packed_isolation(model, "synth_packed")
        trainable_named, _ = select_trainable_params(model, "broad-no-embeddings"), None
        named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

        gen = torch.Generator(device=device).manual_seed(0)
        d1 = torch.randint(10, 1000, (1, 130), generator=gen, device=device)
        d2 = torch.randint(10, 1000, (1, 210), generator=gen, device=device)
        d3 = torch.randint(10, 1000, (1, 170), generator=gen, device=device)
        pad = torch.zeros((1, 50), dtype=torch.long, device=device)

        def mask_prefix(ids, n=20):
            lbl = ids.clone()
            lbl[:, :n] = -100
            return lbl

        l1, l2, l3 = mask_prefix(d1), mask_prefix(d2), mask_prefix(d3)
        lpad = torch.full_like(pad, -100)
        solo_sup = sum((l[:, 1:] != -100).sum() for l in (l1, l2, l3))

        model.zero_grad(set_to_none=True)
        solo_loss = 0.0
        for ids, lbl in ((d1, l1), (d2, l2), (d3, l3)):
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state
            loss = linear_cross_entropy(h, model.lm_head.weight, lbl, ignore_index=-100, shift=True, reduction="sum") / solo_sup
            loss.backward()
            solo_loss += loss.item()
        solo_grads = {n: p.grad.detach().float().cpu() for n, p in named_trainable if p.grad is not None}

        packed_ids = torch.cat([d1, d2, d3, pad], dim=1)
        packed_lbl = torch.cat([l1, l2, l3, lpad], dim=1)
        packed_pos = torch.cat([torch.arange(t.shape[1], device=device) for t in (d1, d2, d3, pad)]).unsqueeze(0)
        cu_cpu = torch.tensor([0, 130, 340, 510, 560], dtype=torch.long)
        packed_batch = {
            "input_ids": packed_ids,
            "labels": packed_lbl,
            "position_ids": packed_pos,
            "cu_seqlens": cu_cpu.to(device),
            "cu_seqlens_cpu": cu_cpu,
        }
        model.zero_grad(set_to_none=True)
        packed_loss = cce_causal_lm_loss(model, packed_batch, reduction="mean")
        packed_loss.backward()

        self.assertAlmostEqual(packed_loss.item(), solo_loss, delta=2e-3)
        cosines = []
        for n, p in named_trainable:
            if p.grad is not None and n in solo_grads:
                g1 = solo_grads[n].flatten()
                g2 = p.grad.detach().float().cpu().flatten()
                if g1.norm() > 0 and g2.norm() > 0:
                    cosines.append(torch.nn.functional.cosine_similarity(g1, g2, dim=0).item())
        cosines.sort()
        self.assertGreater(cosines[0], 0.98)
        self.assertGreater(cosines[len(cosines) // 2], 0.999)

        # Bitwise zero leakage: perturbing Doc 1 and tail padding leaves Doc 2+3 hidden states identical.
        from experiments.llm_train import _packed_base_forward

        d1_alt = torch.randint(10, 1000, (1, 130), generator=gen, device=device)
        pad_alt = torch.randint(10, 1000, (1, 50), generator=gen, device=device)
        with torch.no_grad():
            h_orig = _packed_base_forward(model.model, packed_batch).last_hidden_state
            h_alt = _packed_base_forward(
                model.model,
                {**packed_batch, "input_ids": torch.cat([d1_alt, d2, d3, pad_alt], dim=1)},
            ).last_hidden_state
        self.assertEqual((h_orig[:, 130:510] - h_alt[:, 130:510]).abs().max().item(), 0.0)

        # Unpacked inference (generate path, cu_seqlens=None) remains intact.
        model.eval()
        with torch.no_grad():
            out = model.generate(input_ids=d1[:, :16], max_new_tokens=2, do_sample=False, use_cache=True)
        self.assertEqual(out.shape, (1, 18))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_lfm3_synth_packed_matches_solo_forward_and_backward(self):
        from cut_cross_entropy import linear_cross_entropy
        from transformers import AutoConfig, AutoModelForCausalLM

        device = torch.device("cuda")
        try:
            cfg = AutoConfig.from_pretrained(
                "LiquidAI/LFM3-1.7B-Base",
                revision="545fc8f4c7b5fa9f405105274cd29c4f8f44b526",
                trust_remote_code=True,
                local_files_only=True,
            )
        except OSError:
            self.skipTest("cached LFM3-1.7B-Base config not available locally")

        # Tiny 3-layer LFM3 covering all three layer types: conv, sliding_attention, full_attention.
        # Use head_dim=64 and doc lengths >= 128 so flex_attention uses the training kernel rather than decode.
        cfg.num_hidden_layers = 3
        cfg.layer_types = ["conv", "sliding_attention", "full_attention"]
        cfg.hidden_size = 256
        cfg.intermediate_size = 512
        cfg.num_attention_heads = 4
        cfg.num_key_value_heads = 2
        cfg.head_dim = 64
        cfg.vocab_size = 256
        cfg.pad_token_id = 0
        cfg.sliding_window = 64

        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, attn_implementation="sdpa").to(device=device, dtype=torch.bfloat16)
        prepare_for_training(model, activation_checkpointing=True)
        install_packed_isolation(model, "synth_packed")
        self.assertEqual(model.config._attn_implementation, "flex_attention")
        select_trainable_params(model, "broad-no-embeddings")
        named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

        gen = torch.Generator(device=device).manual_seed(0)
        d1 = torch.randint(10, 200, (1, 130), generator=gen, device=device)
        d2 = torch.randint(10, 200, (1, 150), generator=gen, device=device)
        pad = torch.zeros((1, 40), dtype=torch.long, device=device)
        l1, l2 = d1.clone(), d2.clone()
        l1[:, :10] = -100
        l2[:, :10] = -100
        lpad = torch.full_like(pad, -100)
        solo_sup = (l1[:, 1:] != -100).sum() + (l2[:, 1:] != -100).sum()

        model.zero_grad(set_to_none=True)
        solo_loss = 0.0
        for ids, lbl in ((d1, l1), (d2, l2)):
            pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
            h = model.model(input_ids=ids, position_ids=pos, use_cache=False).last_hidden_state
            loss = linear_cross_entropy(h, model.lm_head.weight, lbl, ignore_index=-100, shift=True, reduction="sum") / solo_sup
            loss.backward()
            solo_loss += loss.item()
        solo_grads = {n: p.grad.detach().float().cpu() for n, p in named_trainable if p.grad is not None}

        packed_ids = torch.cat([d1, d2, pad], dim=1)
        packed_lbl = torch.cat([l1, l2, lpad], dim=1)
        packed_pos = torch.cat([torch.arange(t.shape[1], device=device) for t in (d1, d2, pad)]).unsqueeze(0)
        cu_cpu = torch.tensor([0, 130, 280, 320], dtype=torch.long)
        packed_batch = {
            "input_ids": packed_ids,
            "labels": packed_lbl,
            "position_ids": packed_pos,
            "cu_seqlens": cu_cpu.to(device),
            "cu_seqlens_cpu": cu_cpu,
        }
        model.zero_grad(set_to_none=True)
        packed_loss = cce_causal_lm_loss(model, packed_batch, reduction="mean")
        packed_loss.backward()

        self.assertAlmostEqual(packed_loss.item(), solo_loss, delta=2e-3)
        cosines = []
        for n, p in named_trainable:
            if p.grad is not None and n in solo_grads:
                g1 = solo_grads[n].flatten()
                g2 = p.grad.detach().float().cpu().flatten()
                if g1.norm() > 0 and g2.norm() > 0:
                    cosines.append(torch.nn.functional.cosine_similarity(g1, g2, dim=0).item())
        cosines.sort()
        self.assertGreater(cosines[0], 0.98)
        self.assertGreater(cosines[len(cosines) // 2], 0.999)

        # Bitwise zero leakage: perturbing Doc 1 and tail padding leaves Doc 2 hidden states identical.
        from experiments.llm_train import _packed_base_forward

        d1_alt = torch.randint(10, 200, (1, 130), generator=gen, device=device)
        pad_alt = torch.randint(10, 200, (1, 40), generator=gen, device=device)
        with torch.no_grad():
            h_orig = _packed_base_forward(model.model, packed_batch).last_hidden_state
            h_alt = _packed_base_forward(
                model.model,
                {**packed_batch, "input_ids": torch.cat([d1_alt, d2, pad_alt], dim=1)},
            ).last_hidden_state
        self.assertEqual((h_orig[:, 130:280] - h_alt[:, 130:280]).abs().max().item(), 0.0)

    def test_measure_weight_reads_matches_exact_svd_and_tracks_norm_ratio(self):
        gen = torch.Generator().manual_seed(0)
        # Cover small side (eigvalsh branch), large side (Lanczos branch), and rank-1 counterexample.
        w_small = torch.nn.Parameter(torch.randn(16, 48, generator=gen))
        w_large = torch.nn.Parameter(torch.randn(96, 160, generator=gen))
        w_rank1 = torch.nn.Parameter(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
        named = [
            ("model.layers.0.mlp.up_proj.weight", w_small),
            ("model.layers.1.mlp.up_proj.weight", w_large),
            ("model.layers.0.self_attn.q_proj.weight", w_rank1),
        ]
        init_norms = {p: float(p.detach().float().norm().item()) for _n, p in named}
        # Scale w_large by 2x to verify norm_ratio tracks drift cleanly.
        with torch.no_grad():
            w_large.mul_(2.0)

        got = measure_weight_reads(named, init_norms)

        def exact(w):
            sv = torch.linalg.svdvals(w.detach().float())
            s = min(w.shape)
            f2 = sv.square().sum().item()
            sr = (f2 / sv[0].square().item()) / s
            pr = (f2**2 / sv.pow(4).sum().item()) / s
            return f2, sr, pr

        f_s, sr_s, pr_s = exact(w_small)
        f_l, sr_l, pr_l = exact(w_large)
        f_r, sr_r, pr_r = exact(w_rank1)

        self.assertAlmostEqual(got["weights/norm"], math.sqrt(f_s + f_l + f_r), places=4)
        expected_ratio = math.sqrt((f_s + f_l + f_r) / sum(n**2 for n in init_norms.values()))
        self.assertAlmostEqual(got["weights/norm_ratio"], expected_ratio, places=5)
        self.assertAlmostEqual(got["stable_rank/mlp.up_proj"], 0.5 * (sr_s + sr_l), delta=1e-3)
        self.assertAlmostEqual(got["participation/mlp.up_proj"], 0.5 * (pr_s + pr_l), places=5)
        self.assertAlmostEqual(got["stable_rank/self_attn.q_proj"], sr_r, places=5)
        self.assertAlmostEqual(got["participation/self_attn.q_proj"], pr_r, places=5)
        self.assertAlmostEqual(got["norm_ratio/self_attn.q_proj"], 1.0, places=5)
        self.assertAlmostEqual(
            got["norm_ratio/mlp.up_proj"],
            math.sqrt((f_s + f_l) / (init_norms[w_small] ** 2 + init_norms[w_large] ** 2)),
            places=5,
        )


if __name__ == "__main__":
    unittest.main()
