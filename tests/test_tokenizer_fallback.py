# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from heretic.model import TOKENIZER_COMPAT_SUBFOLDER, load_tokenizer

TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
)


def _tokenizer(template: str | None) -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template=template,
    )


def _write_remote_code_root(directory: Path) -> None:
    # Mimics repositories such as Qwen4, whose root tokenizer is implemented
    # in remote code and cannot be loaded by Transformers alone.
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "RemoteOnlyTokenizer",
                "auto_map": {
                    "AutoTokenizer": ["tokenization_remote.RemoteOnlyTokenizer", None]
                },
            }
        )
    )


class TokenizerFallbackTests(unittest.TestCase):
    def test_loads_root_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _tokenizer(TEMPLATE).save_pretrained(directory)

            tokenizer, uses_compat = load_tokenizer(directory)

            self.assertFalse(uses_compat)
            self.assertEqual(tokenizer.chat_template, TEMPLATE)

    def test_falls_back_when_root_tokenizer_cannot_be_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            _write_remote_code_root(path)
            _tokenizer(TEMPLATE).save_pretrained(path / TOKENIZER_COMPAT_SUBFOLDER)

            tokenizer, uses_compat = load_tokenizer(directory, trust_remote_code=False)

            self.assertTrue(uses_compat)
            self.assertEqual(tokenizer.chat_template, TEMPLATE)

    def test_falls_back_when_root_tokenizer_has_no_chat_template(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            _tokenizer(None).save_pretrained(path)
            _tokenizer(TEMPLATE).save_pretrained(path / TOKENIZER_COMPAT_SUBFOLDER)

            tokenizer, uses_compat = load_tokenizer(directory)

            self.assertTrue(uses_compat)
            self.assertEqual(tokenizer.chat_template, TEMPLATE)

    def test_keeps_root_tokenizer_without_compat_subfolder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _tokenizer(None).save_pretrained(directory)

            tokenizer, uses_compat = load_tokenizer(directory)

            self.assertFalse(uses_compat)
            self.assertIsNone(tokenizer.chat_template)

    def test_raises_root_error_without_compat_subfolder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _write_remote_code_root(Path(directory))

            with self.assertRaises(ValueError):
                load_tokenizer(directory, trust_remote_code=False)


if __name__ == "__main__":
    unittest.main()
