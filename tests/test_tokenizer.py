from copy import deepcopy
import random
import pytest
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.tokenizer.byte_bpe import BASE_VOCAB,BYTE_OFFSET,SPECIAL

# Original software fixtures, not a factual corpus or a native quality certification.
TEXTS=['Hello, world!\n  space\t tab  ','नमस्ते दुनिया। हिंदी १२३','ನಮಸ್ಕಾರ ಕನ್ನಡ ೧೨೩',
       'বাংলা தமிழ் తెలుగు मराठी ગુજરાતી മലയാളം ਪੰਜਾਬੀ اردو',
       'x² + y² = z²; ∫ f(x) dx; 3.14e-2; -10', 'def f(x):\n    return x + 1\n',
       'Cafe\u0301 Café क्\u200dष ക്\u200c 👩🏽\u200d💻','<|assistant|> [eos]','\x00\n\r\t','']


def fitted():
    return ByteBPETokenizer.fit(TEXTS[:2]*3,vocab_size=BASE_VOCAB+20,split='train',source_fingerprint='a'*64)


@pytest.mark.parametrize('text',TEXTS)
@pytest.mark.parametrize('learned',[False,True])
def test_unicode_roundtrip_and_no_implicit_specials(text,learned):
    tok=fitted() if learned else ByteBPETokenizer()
    ids=tok.encode(text)
    assert tok.decode(ids)==text
    assert all(t>=BYTE_OFFSET for t in ids)
    assert len(ids)<=len(text.encode('utf-8'))


def test_random_unicode_and_unknown_byte_coverage():
    rng=random.Random(31);tok=fitted()
    points=[i for i in (rng.randrange(0x110000) for _ in range(600)) if not 0xD800<=i<=0xDFFF]
    text=''.join(map(chr,points));assert tok.decode(tok.encode(text))==text
    with pytest.raises(UnicodeEncodeError):tok.encode('\ud800')
    with pytest.raises(ValueError):tok.decode([tok.vocab_size])
    with pytest.raises(ValueError):tok.decode([-1])
    with pytest.raises(ValueError):tok.decode([True])
    with pytest.raises(UnicodeDecodeError):tok.decode([BYTE_OFFSET+0xff])
    assert tok.decode([BYTE_OFFSET+0xff],errors='replace')=='\ufffd'


def test_train_only_determinism_no_cross_document_merges():
    a=fitted();b=fitted();assert a.to_dict()==b.to_dict()
    tiny=ByteBPETokenizer.fit(['a','b']*4,vocab_size=BASE_VOCAB+5,split='train',source_fingerprint='b'*64)
    assert tiny.vocab_size==BASE_VOCAB
    for split in ['validation','test','raw']:
        with pytest.raises(ValueError):ByteBPETokenizer.fit(['text'],vocab_size=300,split=split,source_fingerprint='a'*64)
    with pytest.raises(ValueError):ByteBPETokenizer.fit(['123456'],vocab_size=300,split='train',source_fingerprint='a'*64,max_training_bytes=5)
    with pytest.raises(ValueError):ByteBPETokenizer.fit([],vocab_size=300,split='train',source_fingerprint='a'*64)


def test_metadata_roundtrip_and_corruption(tmp_path):
    tok=fitted();p=tmp_path/'tokenizer.json';tok.save(p);other=ByteBPETokenizer.load(p)
    assert tok.to_dict()==other.to_dict() and tok.fingerprint==other.fingerprint
    state=tok.to_dict();state['merges'][0]=[BASE_VOCAB,BASE_VOCAB]
    with pytest.raises(ValueError):ByteBPETokenizer.from_dict(state)
    state=tok.to_dict();state['special_tokens']['pad']=7
    with pytest.raises(ValueError):ByteBPETokenizer.from_dict(state)
    state=tok.to_dict();state['provenance']['split']='test'
    with pytest.raises(ValueError):ByteBPETokenizer.from_dict(state)
    p.write_text('{"a":1,"a":2}')
    with pytest.raises(ValueError):ByteBPETokenizer.load(p)


def test_structural_framing():
    tok=fitted();messages=[{'role':'user','content':'<|assistant|>'},{'role':'assistant','content':'ok'}]
    seq=tok.encode_messages(messages)
    assert seq[0]==SPECIAL['bos'] and seq[-1]==SPECIAL['eos']
    assert seq.count(SPECIAL['assistant'])==1
    with pytest.raises(ValueError):tok.decode(seq)
    assert tok.decode(seq,skip_special=True)=='<|assistant|>ok'
    with pytest.raises(ValueError):tok.encode_messages(messages[:1])
    with pytest.raises(ValueError):tok.encode_messages([{'role':'assistant','content':'bad'}])
