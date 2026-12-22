"""Pinned native CoreNLP head selection and inside-factor TreeBinarizer."""
import argparse,json,subprocess,tempfile
from pathlib import Path
from .io import records,sha
from .trees import Tree,nary,brackets

OPTIONS=dict(insideFactor=True,markovFactor=False,markovOrder=0,useWrappingLabels=False,unaryAtTop=False,selectiveSplitThreshold=0.0,markFinalStates=False,simpleLabels=True,noRebinarization=True)

class NativeBinarizer:
    def __init__(self,jar,language):
        self.jar=Path(jar).resolve();self.source=Path(__file__).with_name('NativeCoreNLPBinary.java');self.temp=tempfile.TemporaryDirectory(prefix='native-corenlp-')
        subprocess.run(['javac','-cp',str(self.jar),'-d',self.temp.name,str(self.source)],check=True,capture_output=True,text=True)
        language={'ptb':'english','ctb':'chinese'}.get(language,language)
        self.process=subprocess.Popen(['java','-Xmx2g','-cp',self.temp.name+':'+str(self.jar),'NativeCoreNLPBinary',language],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',bufsize=1)
        self.metadata=dict(binarizer='edu.stanford.nlp.parser.lexparser.TreeBinarizer',head_finder='edu.stanford.nlp.trees.'+('CollinsHeadFinder' if language=='english' else 'international.pennchinese.ChineseHeadFinder'),CoreNLP_version='4.6.0',jar_sha256=sha(self.jar),adapter_sha256=sha(self.source),constructor_options=OPTIONS,punctuation_preprocessing=False,punctuation_grouping_used=False,auxiliary_label_serialization='@BIN@ plus original parent category; native binary structure unchanged')
    def transform(self,tree,words):
        self.process.stdin.write(brackets(tree,words)+'\n');self.process.stdin.flush();line=self.process.stdout.readline()
        if not line:raise ValueError('Native CoreNLP failed: '+self.process.stderr.read())
        result=Tree.load(json.loads(line))
        if nary(result).record()!=nary(tree).record():raise ValueError('Native CoreNLP did not recover the exact original tree')
        if result.leaves()!=tree.leaves() or any(len(n.children)>2 for n in result.nodes()):raise ValueError('Invalid native binary tree')
        return result
    def close(self):
        self.process.stdin.close();code=self.process.wait();error=self.process.stderr.read();self.process.stdout.close();self.process.stderr.close();self.temp.cleanup()
        if code:raise ValueError('Native CoreNLP exited with error: '+error)

def prepare(source,output,language,jar):
    source,output=Path(source),Path(output)
    if output.exists():raise ValueError('Output already exists')
    output.parent.mkdir(parents=True,exist_ok=True);b=NativeBinarizer(jar,language)
    try:
        with tempfile.TemporaryDirectory(prefix='.native-corenlp-',dir=output.parent) as tmp:
            staging=Path(tmp)/'data';staging.mkdir();splits={}
            for split in ('train','dev','test'):
                count=tokens=0
                with (staging/(split+'.binary.jsonl')).open('w') as out:
                    for rec in records(source,split):
                        original=nary(Tree.load(rec['tree']));binary=b.transform(original,rec['words'])
                        out.write(json.dumps(dict(sent_id=rec['sent_id'],words=rec['words'],pos=rec['pos'],tree=binary.record()),ensure_ascii=False)+'\n');count+=1;tokens+=len(rec['words'])
                splits[split]=dict(sentences=count,tokens=tokens,exact_original_tree_recovery=True);print(language,'native CoreNLP',split,count,'verified',flush=True)
            metadata=dict(method='corenlp-head',language=language,**b.metadata,splits=splits)
            (staging/'READY.json').write_text(json.dumps(metadata,indent=2)+'\n');staging.rename(output)
    finally:b.close()
    return metadata

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','output','jar'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--language',choices=('ptb','ctb'),required=True);a=p.parse_args();print(json.dumps(prepare(a.source,a.output,a.language,a.jar),indent=2))
if __name__=='__main__':main()
