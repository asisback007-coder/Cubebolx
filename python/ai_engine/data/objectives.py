"""Role-aware target supervision; no changes to stored conversations/tokenizer state.

Masks align with TOKEN positions. Next-token batching must shift them alongside
labels (mask[1:]), not inputs. User/system tokens still condition assistant logits.
"""
from __future__ import annotations

from ai_engine.tokenizer import ByteBPETokenizer

OBJECTIVES = ('all', 'assistant')


def frame_targets(tokenizer: ByteBPETokenizer, messages: list[dict[str, str]],
                  objective: str = 'all') -> tuple[tuple[int, ...], tuple[bool, ...]]:
    if objective not in OBJECTIVES:
        raise ValueError('Objective must be all or assistant')
    # Reuse complete-conversation validation and structural framing; never parse
    # strings such as "<assistant>" from message content as role markers.
    sequence = tuple(tokenizer.encode_messages(messages))
    if objective == 'all':
        return sequence, (False,) + (True,) * (len(sequence) - 1)
    mask = [False] * len(sequence)
    cursor = 1  # BOS is never predicted.
    for message in messages:
        content_length = len(tokenizer.encode(message['content']))
        # role marker at cursor; content then EOT. Assistant EOT teaches stopping;
        # final conversation EOS is outside the response and is not supervised.
        if message['role'] == 'assistant':
            mask[cursor + 1:cursor + content_length + 2] = [True] * (content_length + 1)
        cursor += content_length + 2
    if cursor != len(sequence) - 1:
        raise RuntimeError('Conversation framing/mask alignment mismatch')
    return sequence, tuple(mask)
