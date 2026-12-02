"""Import every native aligned CoNLL-U Plus tree without reading dependency heads."""
import argparse,json,tempfile
from pathlib import Path
from .supervision import sentences,split_paths,constituency
from .trees import Tree
from .io import sha

def prepare(source,output):
    source,output=Path(source),Path(output)
    if output.exists():raise ValueError('Choose a new source directory')
    output.parent.mkdir(parents=True,exist_ok=True);reports={}
    with tempfile.TemporaryDirectory(prefix='.source-',dir=output.parent) as temp:
        staging=Path(temp)/'data';staging.mkdir()
        for split,path in split_paths(source).items():
            count=tokens=0
            with (staging/(split+'.trees.jsonl')).open('w') as out:
                for record in sentences(path):
                    tree=Tree.load(constituency(record).record());words=[r[1] for r in record['rows']];tags=[n.label for n in tree.nodes() if n.preterminal]
                    out.write(json.dumps(dict(sent_id=record['sent_id'],words=words,pos=tags,tree=tree.record()),ensure_ascii=False)+'\n');count+=1;tokens+=len(words)
            reports[split]=dict(sentences=count,tokens=tokens,native_sha256=sha(path))
        (staging/'READY.json').write_text(json.dumps(dict(splits=reports,all_sentences_retained=True,heads_read=False),indent=2)+'\n');staging.rename(output)
    return reports

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(prepare(a.source,a.output),indent=2))
if __name__=='__main__':main()
