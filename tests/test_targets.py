import unittest
import json,tempfile
from pathlib import Path
from binarization.targets import prepare
from binarization.trees import Tree,nary
from binarization.targets import encode,punctuation,headed,right_branch
class Head:
    def predict(self,parent,children):
        for label in ('VP','V','NN'):
            if label in children:return children.index(label)+1,'fixture'
        return 1,'fixture'
class TargetTests(unittest.TestCase):
    def test_figure_c_and_pure_right(self):
        original=Tree('S',[Tree('NP',[Tree('D',[1]),Tree('JJ',[2]),Tree('NN',[3])]),Tree('VP',[Tree('V',[4]),Tree('N',[5])]),Tree('.',[6])]);words=['The','little','boy','likes','tomatoes','.']
        t,p,k=encode(original,words);punctuation(t,'ptb');bert=headed(t,p,k,Head());right=right_branch(original,words)
        self.assertEqual(bert.children[-1].leaves(),(6,));self.assertEqual(right.children[0].leaves(),(1,2,3));self.assertEqual(right.children[-1].children[0].leaves(),(4,5))
        self.assertEqual(nary(bert).record(),original.record());self.assertEqual(nary(right).record(),original.record())
    def test_literals_and_unary_preserved(self):
        original=Tree('TOP',[Tree('S+literal',[Tree('S+literal',[Tree('N|^',[1]),Tree('V',[2]),Tree('PONCT',[3])])])]);words=['人','vient','.']
        t,p,k=encode(original,words);punctuation(t,'french');bert=headed(t,p,k,Head())
        self.assertEqual(nary(bert).record(),original.record());self.assertEqual(nary(right_branch(original,words)).record(),original.record())

    def test_right_preparation_from_unheaded_source_without_checkpoint(self):
        original=Tree('S',[Tree('N',[1]),Tree('V',[2]),Tree('P',[3])])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';source.mkdir()
            for split in ('train','dev','test'):
                (source/(split+'.trees.jsonl')).write_text(json.dumps(dict(sent_id=split,words=['a','b','.'],pos=['N','V','P'],tree=original.record()))+'\n')
            report=prepare(source,root/'right','french','right-branching')
            self.assertEqual(report['splits']['test']['sentences'],1)
            actual=json.loads((root/'right/test.binary.jsonl').read_text())
            self.assertEqual(nary(Tree.load(actual['tree'])).record(),original.record())
