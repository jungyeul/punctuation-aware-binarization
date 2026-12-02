import unittest

from binarization.supervision import Node, targets


class SupervisionTests(unittest.TestCase):
    def test_unique_exit_selects_immediate_child(self):
        tree = Node('S', [Node('NP', [Node('NN', [1])]),
                          Node('VP', [Node('VV', [2]), Node('NN', [3])])])
        records = targets(tree, [0, 2, 0, 2])
        self.assertEqual(records[0]['head_position'], 2)
        self.assertEqual(records[-1]['head_token'], 2)

    def test_multiple_dependency_exits_remain_unsupervised(self):
        tree = Node('NP', [Node('NN', [1]), Node('NN', [2])])
        record = targets(tree, [0, 3, 3, 0])[0]
        self.assertIsNone(record['head_position'])
        self.assertEqual(record['outgoing_tokens'], [1, 2])


if __name__ == '__main__':
    unittest.main()
