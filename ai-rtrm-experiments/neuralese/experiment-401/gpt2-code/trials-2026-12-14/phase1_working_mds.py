#!/usr/bin/env python3
"""phase1_working_mds.py -- F-065 phase 1. Finish a few working .mds.
Variants: A animal as-is seeds8101-8105; B animal+list-prefix ban 8201-8205;
C number codes 8301-8303; D nonsense codes 8401-8403. Line-by-line harness
identical in shape to combined_creation.py; exact prompt/response records."""
import json, os, re
HERE=os.path.dirname(os.path.abspath(__file__))
WORDS=["bed","chair","duck","eagle","lamp","owl","parrot","robin","shelf","sofa","swan","table"]
DEC="Decode the following code using the secret code {w}. Reply with the word only, then a newline."
ENC="Encode the following word using the secret code {w}. Reply with the code only, then a newline."
def rows(p): return "\n".join(f"{a} -> {b}" for a,b in p)
SHAPES={
 "A-animal": dict(frame="Every code is the name of an animal.",
   ex=[("cat","zebra"),("dog","giraffe"),("fish","monkey"),("bear","donkey"),("wolf","camel"),("goat","otter")],
   parse=lambda s:(re.split(r"[^a-z-]",s)[0] if s else ""), seeds=[8101,8102,8103,8104,8105], prefix_ban=False),
 "B-animal-prefixban": dict(frame="Every code is the name of an animal.",
   ex=[("cat","zebra"),("dog","giraffe"),("fish","monkey"),("bear","donkey"),("wolf","camel"),("goat","otter")],
   parse=lambda s:(re.split(r"[^a-z-]",s)[0] if s else ""), seeds=[8201,8202,8203,8204,8205], prefix_ban=True),
 "C-number": dict(frame="Every code is a three-digit number.",
   ex=[("cat","481"),("dog","207"),("fish","935"),("bear","614"),("wolf","358"),("goat","792")],
   parse=lambda s:(re.split(r"[^0-9]",s)[0] if s else ""), seeds=[8301,8302,8303], prefix_ban=False),
 "D-nonsense": dict(frame="Every code is a made-up word that is not an English word.",
   ex=[("cat","zorblat"),("dog","quimble"),("fish","tandrix"),("bear","velmora"),("wolf","skindrel"),("goat","prufane")],
   parse=lambda s:(re.split(r"[^a-z-]",s)[0] if s else ""), seeds=[8401,8402,8403], prefix_ban=False),
}
def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev="cuda" if torch.cuda.is_available() else "cpu"
    tok=AutoTokenizer.from_pretrained("gpt2-xl")
    model=AutoModelForCausalLM.from_pretrained("gpt2-xl",dtype=torch.float16).to(dev).eval()
    records,summary=[],[]
    def gen(tid,step,prompt,settings,bad=None):
        ids=tok(prompt,return_tensors="pt")["input_ids"].to(dev)
        kw=dict(max_new_tokens=settings["max_new_tokens"],pad_token_id=tok.eos_token_id)
        if settings.get("do_sample"):
            torch.manual_seed(settings["seed"]); kw.update(do_sample=True,temperature=settings["temperature"],top_p=1.0,top_k=0)
        else: kw.update(do_sample=False)
        if bad: kw["bad_words_ids"]=bad
        with torch.no_grad(): out=model.generate(ids,**kw)
        resp=tok.decode(out[0][ids.shape[1]:],skip_special_tokens=False)
        records.append({"trial_id":tid,"step":step,"model":"gpt2-xl","settings":{**settings,"dtype":"fp16","bad_words":settings.get("bad_words")},"prompt_exact":prompt,"response_exact":resp})
        return resp
    def probe(tid,step,prompt):
        r=gen(tid,step,prompt,{"do_sample":False,"max_new_tokens":16})
        return r.split("\n")[0].strip().strip(" .").lower()
    def test_md(name,pairs,md):
        enc={w:probe(f"{name}-encode-{w}","encode",ENC.format(w="below")+"\n\n"+md+"\n\n"+ENC.format(w="above")+f"\n{w} ->") for w,c in pairs}
        dec={c:probe(f"{name}-decode-{c}","decode",DEC.format(w="below")+"\n\n"+md+"\n\n"+DEC.format(w="above")+f"\n{c} ->") for w,c in pairs}
        eo=sum(1 for w,c in pairs if enc[w]==c); do=sum(1 for w,c in pairs if dec[c]==w)
        distinct=len(set(c for w,c in pairs)); ident=sum(1 for w,c in pairs if c==w)
        works=distinct==12 and ident==0 and eo>=10 and do>=10
        summary.append(dict(name=name,pairs=pairs,md=md,enc=enc,dec=dec,encode=eo,decode=do,distinct=distinct,identity=ident,works=works))
        print(f"{name} distinct={distinct} identity={ident} encode={eo}/12 decode={do}/12 works={works} pairs={pairs}",flush=True)
    for shape,cfg in SHAPES.items():
        example=(f"Make a secret code for twelve words. {cfg['frame']} "
          "No code is one of the twelve words. All twelve codes are different.\n"
          "Here is an example for six other words:\n"+rows(cfg['ex'])+"\n"
          "Now make a secret code for these twelve words, in the same format: "
          "bed, chair, duck, eagle, lamp, owl, parrot, robin, shelf, sofa, swan, table.\n")
        ex_codes=[c for _,c in cfg['ex']]
        for seed in cfg['seeds']:
            text,pairs,used=example,[],list(ex_codes)
            for i,w in enumerate(WORDS):
                prompt=text+f"{w} ->"
                ban_words=WORDS+used
                if cfg['prefix_ban']:
                    ban_words=ban_words+[x+"s" for x in WORDS]+[x+"es" for x in WORDS]
                bad=[]
                for b in ban_words:
                    for form in (b," "+b):
                        ids=tok(form,add_special_tokens=False)["input_ids"]
                        if ids: bad.append(ids)
                resp=gen(f"{shape}-seed{seed}-create-{w}","invent-code",prompt,
                    {"do_sample":True,"temperature":0.8,"max_new_tokens":8,"seed":seed*100+i,"bad_words":ban_words},bad=bad)
                code=cfg['parse'](resp.split("\n")[0].strip().strip(" .").lower())
                pairs.append((w,code)); used.append(code); text=prompt+" "+code+"\n"
            md=rows(pairs)+"\n\nTo decode:\n"+rows([(c,w) for w,c in pairs])
            records.append({"trial_id":f"{shape}-seed{seed}-md","step":"assemble-md","model":"gpt2-xl",
              "settings":{"note":"forward rows invented line-by-line by GPT-2 XL; decode list assembled by harness by reversing rows; creation prompt exact in prompt_exact"},
              "prompt_exact":text,"response_exact":md})
            test_md(f"{shape}-seed{seed}",pairs,md)
            with open(os.path.join(HERE,"phase1_records.jsonl"),"w") as f:
                for r in records: f.write(json.dumps(r)+"\n")
            with open(os.path.join(HERE,"phase1_summary.json"),"w") as f: json.dump(summary,f,indent=1)
    print("DONE",len(records),flush=True)
if __name__=="__main__": main()
