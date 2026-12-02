"""Indexed tree serialization and exact removal of explicit auxiliary nodes."""
from dataclasses import dataclass

AUX = "@BIN@"

@dataclass
class Tree:
    label:str
    children:list
    artificial:bool=False
    reduce_direction:str|None=None
    @property
    def preterminal(self):return len(self.children)==1 and isinstance(self.children[0],int)
    def leaves(self):return tuple(self.children) if self.preterminal else tuple(i for c in self.children for i in c.leaves())
    def record(self):return dict(label=self.label,children=self.children if self.preterminal else [c.record() for c in self.children],artificial=self.artificial,reduce_direction=self.reduce_direction)
    @classmethod
    def load(cls,x):
        children=x['children']
        if not children:raise ValueError('Empty nodes are unsupported')
        if isinstance(children[0],dict):children=[cls.load(c) for c in children]
        elif len(children)!=1 or type(children[0]) is not int:raise ValueError('Expected indexed POS preterminals')
        direction=x.get('reduce_direction')
        if direction is None and len(children)==2 and x.get('head_child') in (1,2):direction='left' if x['head_child']==1 else 'right'
        return cls(x['label'],children,x.get('artificial',False),direction)
    def nodes(self):
        yield self
        if not self.preterminal:
            for c in self.children:yield from c.nodes()


def nary(tree):
    if tree.preterminal:return Tree(tree.label,list(tree.children),tree.artificial)
    children=[]
    for child in tree.children:
        result=nary(child);children.extend(result.children if child.artificial else [result])
    return Tree(tree.label,children,tree.artificial)


def brackets(tree,words):
    if tree.preterminal:
        w=words[tree.children[0]-1].replace('(','-LRB-').replace(')','-RRB-')
        return '('+tree.label+' '+w+')'
    return '('+tree.label+' '+' '.join(brackets(c,words) for c in tree.children)+')'
