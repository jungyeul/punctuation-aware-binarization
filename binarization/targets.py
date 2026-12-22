"""Three target constructions, separate from the generic BU parser."""
import argparse,copy,json,tempfile,unicodedata
from pathlib import Path
from nltk import Tree as NTree
from nltk.tree.transforms import chomsky_normal_form
from .io import records,sha
from .trees import Tree,nary,AUX
from .punctuation import (process_punctuation,processing_punctuation_v2,binarize_tree_head_driven,LEFT_PUNCT_EN,RIGHT_PUNCT_EN,PAIR_MAP_EN)


def encode(original,words):
    positions={};originals={}
    def visit(t):
        result=NTree(t.label,[words[t.children[0]-1]] if t.preterminal else [visit(c) for c in t.children])
        originals[id(result)]=t.label
        if t.preterminal:positions[id(result)]=t.children[0]
        return result
    return visit(original),positions,originals


def punctuation(tree,language):
    if language in ('ptb','english'):return process_punctuation(tree,'en')
    if language in ('ctb','chinese'):return process_punctuation(tree,'zh')
    if language=='french':return process_punctuation(tree,'fr')
    # The supplied algorithm is parameterized by punctuation inventories. Extend
    # its inventories, not its algorithm, to the other SPMRL languages.
    left=set(LEFT_PUNCT_EN);right=set(RIGHT_PUNCT_EN);pairs=dict(PAIR_MAP_EN)
    pairs.update({'“':'”','‘':'’','«':'»','‹':'›','（':'）','【':'】','「':'」','『':'』','《':'》','〈':'〉'})
    for word in tree.leaves():
        if word and all(unicodedata.category(c).startswith('P') for c in word):
            if unicodedata.category(word[0]) in ('Ps','Pi'):left.add(word)
            else:right.add(word)
    if language=='german':
        pairs.update({'„':'“','‚':'‘'});left.update(('„','‚'));right.update(('“','‘'));left.difference_update(('“','‘'))
    return processing_punctuation_v2(tree,left,right,pairs)


def clean(t,originals):return originals.get(id(t),t.label().lstrip('@'))


def right_branch(original,words):
    tree,positions,originals=encode(original,words)
    chomsky_normal_form(tree,factor='right',horzMarkov=None,vertMarkov=0)
    def decode(t):
        if id(t) in positions:return Tree(originals[id(t)],[positions[id(t)]])
        artificial=id(t) not in originals
        label=AUX+t.label().split('|<',1)[0] if artificial else originals[id(t)]
        return Tree(label,[decode(c) for c in t],artificial,'right' if len(t)==2 else None)
    return decode(tree)


def headed(tree,positions,originals,predictor):
    heads={}
    def calculate(t):
        if id(t) in positions:heads[id(t)]=positions[id(t)];return heads[id(t)]
        child_heads=[calculate(c) for c in t]
        position=1 if len(t)==1 else predictor.predict(clean(t,originals),[clean(c,originals) for c in t])[0]
        heads[id(t)]=child_heads[position-1];return heads[id(t)]
    calculate(tree)
    def find_head(children,parent):
        return predictor.predict(parent.lstrip('@'),[clean(c,originals) for c in children])[0]
    binarize_tree_head_driven(tree,find_head,collapse_unary_chains=False)
    def decode(t,owner=None):
        if id(t) in positions:
            i=positions[id(t)];return Tree(originals[id(t)],[i]),i
        desired=heads.get(id(t),owner);children=[];child_heads=[]
        for c in t:
            decoded,h=decode(c,desired);children.append(decoded);child_heads.append(h)
        coverage={i for c in children for i in c.leaves()}
        if desired not in coverage:desired=child_heads[0]
        if desired not in child_heads:raise ValueError('Binarization did not expose its selected child')
        artificial=id(t) not in originals;label=AUX+t.label().lstrip('@') if artificial else originals[id(t)]
        direction=('left' if child_heads.index(desired)==0 else 'right') if len(children)==2 else None
        return Tree(label,children,artificial,direction),desired
    return decode(tree)[0]


def prepare(source,output,language,method,checkpoint=None,device='cpu',memory_gib=None):
    source,output=Path(source),Path(output)
    if output.exists():raise ValueError('Choose a new target directory')
    output.parent.mkdir(parents=True,exist_ok=True)
    info=dict(language=language,method=method,unary_policy='Preserve every original unary node',punctuation='Punctuation processing before head-outward binarization' if method=='bert-head' else 'No punctuation preprocessing',source_sha256={s:sha(source/(s+('.binary.jsonl' if (source/(s+'.binary.jsonl')).exists() else '.trees.jsonl'))) for s in ('train','dev','test')})
    with tempfile.TemporaryDirectory(prefix='.targets-',dir=output.parent) as temp:
        staging=Path(temp)/'data';staging.mkdir()
        predictor=None
        if method=='bert-head':
            from .bert_head import Predictor
            structures=Path(temp)/'structures.jsonl'
            with structures.open('w') as f:
                for split in ('train','dev','test'):
                    for record in records(source,split):
                        original=nary(Tree.load(record['tree']));t,_,known=encode(original,record['words']);punctuation(t,language)
                        for node in t.subtrees():
                            if len(node)>1 and isinstance(node[0],NTree):f.write(json.dumps(dict(parent=clean(node,known),children=[clean(c,known) for c in node]))+'\n')
            predictor=Predictor(checkpoint,device,memory_gib);predictor.precompute([structures],batch_size=32)
            info.update(checkpoint_sha256=sha(checkpoint),punctuation_source_sha256=sha(Path(__file__).with_name('punctuation.py')),punctuation_inventory='Supplied French/English/Chinese tables; EN+Unicode P-category extension for other SPMRL languages')
        counts={}
        for split in ('train','dev','test'):
            count=tokens=0
            with (staging/(split+'.binary.jsonl')).open('w') as out:
                for record in records(source,split):
                    original=nary(Tree.load(record['tree']));words=record['words']
                    if method=='right-branching':binary=right_branch(original,words)
                    elif method=='bert-head':
                        t,positions,known=encode(original,words);punctuation(t,language);binary=headed(t,positions,known,predictor)
                    else:raise ValueError('Unknown target construction')
                    if nary(binary).record()!=original.record():raise ValueError('Original n-ary tree was not restored: '+record['sent_id'])
                    if binary.leaves()!=tuple(range(1,len(words)+1)) or any(len(n.children)>2 for n in binary.nodes()):raise ValueError('Invalid binary target')
                    out.write(json.dumps(dict(sent_id=record['sent_id'],words=words,pos=record['pos'],tree=binary.record()),ensure_ascii=False)+'\n');count+=1;tokens+=len(words)
            counts[split]=dict(sentences=count,tokens=tokens,exact_original_tree_recovery=True)
            print(language,method,split,count,'verified',flush=True)
        info['splits']=counts;(staging/'READY.json').write_text(json.dumps(info,indent=2)+'\n');staging.rename(output)
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--language',required=True);p.add_argument('--method',choices=('bert-head','right-branching'),required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--device',default='cpu');p.add_argument('--memory-gib',type=float)
    a=p.parse_args()
    if a.method=='bert-head' and a.checkpoint is None:p.error('BERT-head preparation requires a frozen head checkpoint')
    print(json.dumps(prepare(a.source,a.output,a.language,a.method,a.checkpoint,a.device,a.memory_gib),indent=2))

if __name__=='__main__':main()
