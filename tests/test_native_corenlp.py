"""Native CoreNLP integration; set CORENLP_JAR to the pinned 4.6.0 jar."""
import os,unittest
from pathlib import Path
from binarization.trees import Tree,nary
from binarization.native_corenlp import NativeBinarizer
from binarization.targets import encode,punctuation,headed

class SameHead:
    def predict(self,parent,children):
        for label in ('VP','VBZ','VV','NNS','NN'):
            if label in children:return children.index(label)+1,'fixture'
        return 1,'fixture'

@unittest.skipUnless(os.environ.get('CORENLP_JAR'),'CORENLP_JAR not supplied')
class NativeTests(unittest.TestCase):
    def test_native_figure_b_versus_same_head_punctuation_aware_c(self):
        original=Tree('TOP',[Tree('S',[Tree('NP',[Tree('DT',[1]),Tree('JJ',[2]),Tree('NN',[3])]),Tree('VP',[Tree('VBZ',[4]),Tree('NP',[Tree('JJ',[5]),Tree('NNS',[6])])]),Tree('.',[7])])])
        words=['The','little','boy','likes','red','tomatoes','.'];b=NativeBinarizer(Path(os.environ['CORENLP_JAR']),'ptb')
        try:binary=b.transform(original,words)
        finally:b.close()
        t,pos,known=encode(original,words);punctuation(t,'ptb');aware=headed(t,pos,known,SameHead())
        self.assertEqual(binary.children[0].children[1].leaves(),(4,5,6,7))
        self.assertEqual(aware.children[0].children[0].leaves(),(1,2,3,4,5,6))
        self.assertEqual(nary(binary).record(),original.record())
        self.assertEqual(b.metadata['binarizer'],'edu.stanford.nlp.parser.lexparser.TreeBinarizer')
        self.assertFalse(b.metadata['punctuation_grouping_used'])
    def test_chinese_unicode_and_repeated_unary_nodes(self):
        original=Tree('TOP',[Tree('IP',[Tree('NP-SBJ',[Tree('NP',[Tree('NP',[Tree('NN',[1])])])]),Tree('VP',[Tree('VV',[2])]),Tree('PU',[3])])]);words=['人','来','。'];b=NativeBinarizer(Path(os.environ['CORENLP_JAR']),'ctb')
        try:binary=b.transform(original,words)
        finally:b.close()
        self.assertEqual(nary(binary).record(),original.record())
        self.assertEqual(binary.children[0].children[1].leaves(),(2,3))
