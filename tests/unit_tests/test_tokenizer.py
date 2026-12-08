# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest
from forge.data.tokenizer import HuggingFaceModelTokenizer
from forge.data.utils import TuneMessage as Message
from tokenizers import pre_tokenizers, Tokenizer
from tokenizers.models import WordLevel

# Minimal ChatML-style template: the generation prompt is an extra
# "<|im_start|> assistant" header appended after the conversation.
CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> "
    "{% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
)


@pytest.fixture
def tokenizer(tmp_path):
    words = ["[UNK]", "user", "assistant", "say", "hi", "hello", "there"]
    vocab = {w: i for i, w in enumerate(words)}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    tok.save(str(tmp_path / "tokenizer.json"))
    config = {
        "tokenizer_class": "TestTokenizer",
        "bos_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
        "chat_template": CHAT_TEMPLATE,
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    return HuggingFaceModelTokenizer(
        str(tmp_path / "tokenizer.json"),
        tokenizer_config_json_path=str(tmp_path / "tokenizer_config.json"),
    )


def _decode(tokenizer, ids):
    return [tokenizer.base_tokenizer.tokenizer.id_to_token(i) for i in ids]


class TestHuggingFaceModelTokenizer:
    def test_no_generation_prompt_after_final_assistant_turn(self, tokenizer):
        """A finished conversation (SFT sample) must not get a trailing
        assistant header: it would be trained as part of the target."""
        messages = [
            Message(role="user", content="say hi", masked=True),
            Message(role="assistant", content="hello there", masked=False),
        ]
        tokens, mask = tokenizer.tokenize_messages(messages)
        pieces = _decode(tokenizer, tokens)
        assert pieces == [
            "<|im_start|>", "user", "say", "hi", "<|im_end|>",
            "<|im_start|>", "assistant", "hello", "there", "<|im_end|>",
            "<|im_end|>",  # appended eos
        ]  # fmt: skip
        trained = [p for p, m in zip(pieces, mask) if not m]
        # only one assistant header, the one that opens the reply
        assert trained.count("assistant") == 1

    def test_generation_prompt_kept_for_open_prompt(self, tokenizer):
        """When the last message is not from the assistant (inference prompt),
        the generation prompt is still appended."""
        messages = [Message(role="user", content="say hi", masked=True)]
        tokens, _ = tokenizer.tokenize_messages(messages)
        pieces = _decode(tokenizer, tokens)
        assert pieces[-3:-1] == ["<|im_start|>", "assistant"]
