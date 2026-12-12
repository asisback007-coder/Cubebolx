"""Own-byte/BPE compression/Unicode study on train-fitted, validation-only text."""
from __future__ import annotations
import time
from ai_engine.data import load_local_pilot
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.storage.jsonio import write_json
from .configuration import ROOT, read_config

FIXTURES = {
    'en': 'Hello, world.', 'hi': 'नमस्ते दुनिया', 'kn': 'ನಮಸ್ಕಾರ ಜಗತ್ತು', 'bn': 'নমস্কার',
    'ta': 'வணக்கம்', 'te': 'నమస్కారం', 'mr': 'नमस्कार', 'gu': 'નમસ્તે',
    'ml': 'നമസ്കാരം', 'pa_gurmukhi': 'ਸਤ ਸ੍ਰੀ ਅਕਾਲ',
    'code': 'def square(x):\n    return x ** 2\n',
    'math': '∫₀¹ x² dx = 1/3; α + β = γ',
    'numbers': '0123456789 ०१२३४५६७८९ ೦೧೨೩೪೫೬೭೮೯',
    'unicode': 'e\u0301 é क\u200dष ಕ\u200cಷ 👩🏽‍💻\t\n<assistant>'}


def run():
    config = read_config()
    bundle = load_local_pilot(ROOT, expected_inventory_sha256=config['dataset_inventory_sha256'])
    texts = {s: [text for r in bundle.records[s] for _, text in r.turns] for s in ['train', 'validation']}
    reports = []
    for size in [263, 320, 384, 512]:
        start = time.perf_counter()
        tok = (ByteBPETokenizer() if size == 263 else ByteBPETokenizer.fit(texts['train'], vocab_size=size,
               split='train', source_fingerprint=bundle.training_fingerprint))
        fit_seconds = time.perf_counter() - start
        splits = {}
        for split, messages in texts.items():
            start = time.perf_counter()
            ids = [tok.encode(text) for text in messages]
            encoded_seconds = time.perf_counter() - start
            assert all(tok.decode(tokens) == text for tokens, text in zip(ids, messages))
            splits[split] = {'messages': len(messages), 'content_utf8_bytes': sum(len(t.encode()) for t in messages),
                             'content_tokens': sum(map(len, ids)), 'encoding_seconds': encoded_seconds,
                             'all_roundtrips_exact': True}
        fixtures = {}
        for label, text in FIXTURES.items():
            tokens = tok.encode(text)
            assert tok.decode(tokens) == text
            fixtures[label] = {'text': text, 'codepoints': len(text), 'utf8_bytes': len(text.encode()),
                               'tokens': len(tokens), 'tokens_per_codepoint': len(tokens) / len(text), 'roundtrip': True}
        reports.append({'vocabulary_size': tok.vocab_size, 'fit_seconds': fit_seconds, 'fingerprint': tok.fingerprint,
                        'fitting_scope': 'fixed bytes, no fit' if size == 263 else '101 permitted TRAIN records only',
                        'splits': splits, 'software_fixtures_not_native_review': fixtures})
    report = {'scope': 'Tokenizer engineering/compression diagnostics, not multilingual capability or native data collection.',
              'dataset_fingerprint': bundle.fingerprint, 'training_fingerprint': bundle.training_fingerprint,
              'test_text_used': False, 'configuration_selection': '384 fixed before language-model ablations; no tokenizer chosen using test data.',
              'variants': reports, 'unimplemented_alternatives': ['Unigram probabilistic subwords', 'script-aware pretokenization'],
              'limitations': ['No approved native-language fitting corpus', 'No pretrained tokenizer', 'Code points are not graphemes',
                              'Small hand-written strings test software encoding, not fluency or native authorship',
                              'Perplexities across different tokenizations are not directly comparable']}
    write_json(ROOT / 'docs/reports/improvement_tokenizer_comparison.json', report)
    print([(r['vocabulary_size'], r['splits']['validation']['content_tokens']) for r in reports])
    return report


if __name__ == '__main__':
    run()
