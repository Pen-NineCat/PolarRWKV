"""Validate curated English editions and reconstruct the training-only byte streams."""
import hashlib
import re
import unicodedata
import zlib

import numpy as np
import torch

from Benchmarks.ByteLM import BOS_ID, BYTE_OFFSET, CORPUS_SPECS, EOS_ID, strip_gutenberg
from Experiments.fetch_diverse_books import RAW, URL, LIST
from Experiments import train_l8_wkv_t4 as wkv
from Experiments.train_long_pairs import need, sha

ALIASES = ("currer bell","mary ann evans","mary anne evans","marian evans","elizabeth cleghorn",
           "herbert george wells","john griffith chaney","edith newbold jones","george eliot",
           "bronte","melville","stephen crane","wharton","gaskell","doyle","stevenson",
           "henry james","wilde","wells","jack london")


def canonical(s):
    s = unicodedata.normalize("NFKD",s.casefold()).encode("ascii","ignore").decode()
    return " ".join(re.findall("[a-z0-9]+",s))


def metadata(i):
    f = RAW/f"pg{i}.txt"
    text = f.read_bytes().decode("utf-8-sig").replace("\r\n","\n").replace("\r","\n")
    head,sep,_ = text.partition("*** START OF ")
    need(sep and "*** END OF " in text and len(head)<10000 and
         re.search(rf"(?i)(?:ebook #|ebooks/){i}\b",head),f"Edition {i}")
    def field(key):
        hit = re.search(rf"(?im)^{key}:\s*([^\n]+(?:\n[ \t]+[^\s][^\n]*)*)",head)
        return " ".join(hit[1].split()) if hit else ""
    title,author,language = map(field,("Title","Author","Language"))
    need(language=="English" and author and title,f"Metadata {i} {language}")
    body = strip_gutenberg(text).encode()
    need(len(body)>90000 and b"*** START OF " not in body and b"*** END OF " not in body,f"Body {i}")
    return dict(id=i,title=title,author=author,url=URL.format(i),raw_sha256=sha(f),
                body_sha256=hashlib.sha256(body).hexdigest(),size=len(body)),body


def tokens(body):
    return re.findall(rb"[a-z0-9]+",body.lower())


def roll(words,width=48):
    # XOR is only a candidate filter. Compare all 48 words in order before reporting a match.
    codes = np.fromiter((zlib.crc32(w) for w in words),dtype=np.uint32,count=len(words))
    sums = np.empty(len(words)+1,dtype=np.uint32)
    sums[0] = 0
    np.bitwise_xor.accumulate(codes,out=sums[1:])
    return sums[width:]^sums[:-width]


def index_eval(held):
    index = {}
    for label,body in held:
        words = tokens(body)
        for start,key in enumerate(roll(words)[::16]):
            index.setdefault(int(key),set()).add(tuple(words[start*16:start*16+48]))
    return index,np.fromiter(index,dtype=np.uint32)


def overlap(body,lookup):
    index,keys = lookup
    ws = tokens(body)
    codes = roll(ws)
    return sum(tuple(ws[j:j+48]) in index[int(codes[j])] for j in np.flatnonzero(np.isin(codes,keys,kind="sort")))


def raw(stream):
    return (stream[1:-1]-BYTE_OFFSET).to(torch.uint8).numpy().tobytes()


def encode(body):
    output = torch.empty(len(body)+2,dtype=torch.long)
    output[0],output[-1] = BOS_ID,EOS_ID
    output[1:-1].copy_(torch.from_numpy(np.frombuffer(body,dtype=np.uint8).copy()))
    output[1:-1].add_(BYTE_OFFSET)
    return output


def corpus(streams):
    books,meta = wkv.books()
    held = [(k,raw(t)) for split in ("internal_val","heldout_test") for k,t in streams[split]]
    held += [(k,raw(t)) for k,t in books]
    lookup = index_eval(held)
    banned = {int(work.split("_")[-1]) for _,work,_,_ in CORPUS_SPECS}|{int(b["id"]) for b in meta}
    denied = [canonical(a.split(" (")[0]) for _,_,a,_ in CORPUS_SPECS]
    denied += [canonical(b["author"]) for b in meta]+list(ALIASES)
    docs = list(streams["train"])
    used = {hashlib.sha256(raw(t)).hexdigest() for _,t in docs}
    used.update(hashlib.sha256(body).hexdigest() for _,body in held)
    audit = {}
    for work,stream in docs:
        audit[work] = overlap(raw(stream),lookup)
    added = []
    for line in LIST.read_text(encoding="utf8").splitlines()[1:]:
        idstr,author,title,digest = line.split("\t")
        i = int(idstr)
        info,body = metadata(i)
        need((info["author"],info["title"],info["raw_sha256"])==(author,title,digest),f"Changed book {i}")
        name = " "+canonical(author)+" "
        need(not any(" "+a+" " in name for a in denied),f"Author {i}")
        need(i not in banned and info["body_sha256"] not in used,f"Duplicate {i}")
        audit[idstr] = overlap(body,lookup)
        need(audit[idstr]==0,f"Held-out passage in {i}")
        used.add(info["body_sha256"])
        banned.add(i)
        docs.append(("pg"+idstr,encode(body)))
        added.append(info)
    size = sum(len(t)-2 for _,t in docs)
    need(size>=40960000 and not any(audit.values()),"Corpus size or overlap")
    return docs,dict(added=added,total_bytes=size,train_works=len(docs),list_sha=sha(LIST),
                     excluded=[dict(work=k,sha256=hashlib.sha256(b).hexdigest()) for k,b in held],
                     overlap_48_words_stride16=audit,authors=sorted(set(canonical(x["author"]) for x in added)))
