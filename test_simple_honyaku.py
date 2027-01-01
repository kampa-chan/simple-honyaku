import json
import os
import subprocess
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock

import simple_honyaku as sh


def completed(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class ResolveProviderTest(unittest.TestCase):
    def test_claude_defaults_to_sonnet(self):
        self.assertEqual(sh.resolve_provider("claude", None), ("claude", "sonnet"))
        self.assertEqual(sh.resolve_provider("claude", "opus"), ("claude", "opus"))

    def test_codex_is_alias_for_openai(self):
        self.assertEqual(sh.resolve_provider("codex", None), ("openai", None))
        self.assertEqual(sh.resolve_provider("openai", "some-model"), ("openai", "some-model"))


class CacheKeyTest(unittest.TestCase):
    def test_claude_key_matches_legacy_formula(self):
        texts = ["Hello.", "World."]
        legacy = sha256(
            json.dumps(["sonnet", sh.PROMPT, sh.SCHEMA, texts]).encode()
        ).hexdigest()
        self.assertEqual(sh.cache_key("claude", "sonnet", texts), legacy)

    def test_keys_differ_by_provider_and_model(self):
        texts = ["Hello."]
        keys = {
            sh.cache_key("claude", "sonnet", texts),
            sh.cache_key("openai", None, texts),
            sh.cache_key("openai", "some-model", texts),
        }
        self.assertEqual(len(keys), 3)


class ParseTranslationsTest(unittest.TestCase):
    def test_orders_by_id_and_strips(self):
        structured = {
            "translations": [
                {"id": 1, "text": " 世界 "},
                {"id": 0, "text": "こんにちは"},
            ]
        }
        self.assertEqual(
            sh.parse_translations(structured, ["Hello", "World"], "Codex"),
            ["こんにちは", "世界"],
        )

    def test_rejects_missing_duplicate_and_empty(self):
        cases = [
            {"translations": [{"id": 0, "text": "a"}]},
            {
                "translations": [
                    {"id": 0, "text": "a"},
                    {"id": 0, "text": "b"},
                ]
            },
            {
                "translations": [
                    {"id": 0, "text": "a"},
                    {"id": 1, "text": "  "},
                ]
            },
            {"translations": "nope"},
            None,
        ]
        for structured in cases:
            with self.subTest(structured=structured):
                with self.assertRaises(RuntimeError):
                    sh.parse_translations(structured, ["a", "b"], "Codex")


class ClaudeBatchTest(unittest.TestCase):
    def test_command_and_env(self):
        envelope = {
            "is_error": False,
            "structured_output": {"translations": [{"id": 0, "text": "訳"}]},
        }
        env = {key: "secret" for key in sh.CLAUDE_ENV_KEYS}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(
                sh.subprocess, "run", return_value=completed(json.dumps(envelope))
            ) as run,
        ):
            self.assertEqual(sh.translate_batch(["Hello"], "claude", "sonnet"), ["訳"])
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ["claude", "-p"])
        self.assertIn("--safe-mode", command)
        self.assertEqual(command[command.index("--model") + 1], "sonnet")
        self.assertEqual(
            json.loads(run.call_args.kwargs["input"]),
            [{"id": 0, "text": "Hello"}],
        )
        for key in sh.CLAUDE_ENV_KEYS:
            self.assertNotIn(key, run.call_args.kwargs["env"])


class OpenAIBatchTest(unittest.TestCase):
    def fake_run(self, translations):
        def run(command, **kwargs):
            output = Path(command[command.index("--output-last-message") + 1])
            output.write_text(
                json.dumps({"translations": translations}), encoding="utf-8"
            )
            schema = Path(command[command.index("--output-schema") + 1])
            self.assertEqual(json.loads(schema.read_text(encoding="utf-8")), sh.SCHEMA)
            return completed()

        return run

    def test_command_env_and_result_without_model(self):
        env = {key: "secret" for key in sh.OPENAI_ENV_KEYS}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(
                sh.subprocess,
                "run",
                side_effect=self.fake_run([{"id": 0, "text": "訳"}]),
            ) as run,
        ):
            self.assertEqual(sh.translate_batch(["Hello"], "openai", None), ["訳"])
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ["codex", "exec"])
        for flag in (
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
        ):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index("--sandbox") + 1], "read-only")
        self.assertNotIn("--model", command)
        self.assertEqual(command[-1], sh.PROMPT)
        self.assertEqual(
            json.loads(run.call_args.kwargs["input"]),
            [{"id": 0, "text": "Hello"}],
        )
        for key in sh.OPENAI_ENV_KEYS:
            self.assertNotIn(key, run.call_args.kwargs["env"])

    def test_model_is_passed_through(self):
        with mock.patch.object(
            sh.subprocess,
            "run",
            side_effect=self.fake_run([{"id": 0, "text": "訳"}]),
        ) as run:
            sh.translate_batch(["Hello"], "openai", "some-model")
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--model") + 1], "some-model")

    def test_nonzero_exit_reports_login_hint(self):
        with mock.patch.object(
            sh.subprocess,
            "run",
            return_value=completed(stderr="boom", returncode=1),
        ):
            with self.assertRaisesRegex(RuntimeError, "codex login"):
                sh.translate_batch(["Hello"], "openai", None)

    def test_missing_executable(self):
        with mock.patch.object(sh.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "インストール"):
                sh.translate_batch(["Hello"], "openai", None)


class CheckOpenAILoginTest(unittest.TestCase):
    def test_accepts_chatgpt_login(self):
        with mock.patch.object(
            sh.subprocess,
            "run",
            return_value=completed(stdout="Logged in using ChatGPT"),
        ) as run:
            sh.check_openai_login()
        self.assertEqual(run.call_args.args[0], ["codex", "login", "status"])

    def test_rejects_api_key_and_logged_out(self):
        for output in ("Logged in using an API key", "Not logged in"):
            with self.subTest(output=output):
                with mock.patch.object(
                    sh.subprocess,
                    "run",
                    return_value=completed(stderr=output, returncode=1),
                ):
                    with self.assertRaisesRegex(RuntimeError, "ChatGPT"):
                        sh.check_openai_login()


if __name__ == "__main__":
    unittest.main()
