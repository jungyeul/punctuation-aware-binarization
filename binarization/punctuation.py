from __future__ import annotations
# Extracted unchanged from the supplied headedness_pipeline.
# Binarization source SHA256: 0d73fa40625a308107cf08ab82d16d0cc06a25964544181da41aa889a594689f
# Punctuation source SHA256: cee49af3ea0a4909cd28e8fe969b03b70b47ba02442fcf822c0d2ec1c9db106d
"""Language-specific punctuation reattachment and un-CNF utilities for constituency trees."""

from typing import Dict, Set

from nltk.tree import Tree

# English punctuation sets and pairing map
RIGHT_PUNCT_EN: Set[str] = {
    ".", ",", ":", ";", "!", ")", "]", "}", "'", '"', "''", ">", "?", "-RRB-", "...",
}
LEFT_PUNCT_EN: Set[str] = {"<", "(", "[", "`", "``", "-LRB-"}
PAIR_MAP_EN: Dict[str, str] = {
    "``": "''",
    "(": ")",
    "-LRB-": "-RRB-",
    "“": "”",
    "<": ">",
    "[": "]",
}

# Chinese punctuation sets and pairing map
RIGHT_PUNCT_ZH: Set[str] = {
    "!", ",", ".", ":", "?", "∶", "、", "。", "〉", "》", "」", "』",
    "！", "）", "，", "．", "／", "：", "；", "＞", "？", "’", "”", "…",
}
LEFT_PUNCT_ZH: Set[str] = {"`", "‘", "“", "〈", "《", "「", "『", "（", "＊", "*"}
PAIR_MAP_ZH: Dict[str, str] = {
    "“": "”",
    "‘": "’",
    "（": "）",
    "(": ")",
    "《": "》",
    "〈": "〉",
    "【": "】",
    "『": "』",
    "「": "」",
}

# French punctuation sets and pairing map
RIGHT_PUNCT_FR: Set[str] = {
    ",", ".", "-", '"', "-RRB-", ":", "?", "...", ";", "!", "/", "]", "=",
}
LEFT_PUNCT_FR: Set[str] = {"-LRB-", "[", "-LRB-*-RRB-"}
PAIR_MAP_FR: Dict[str, str] = {
    "-LRB-": "-RRB-",
    "[": "]",
}


def un_chomsky_normal_forms(
    tree: Tree,
    expand_unary: bool = True,
    child_char: str = "@",
    parent_char: str = "^",
    unary_char: str = "+",
) -> None:
    """Undo binarization (removing '@' nodes) and optionally expand collapsed '+' unary chains."""
    node_list = [(tree, None)]
    while node_list:
        node, parent = node_list.pop()
        if not isinstance(node, Tree):
            continue

        child_index = node.label().find(child_char)
        if child_index != -1 and parent is not None:
            node_index = parent.index(node) if node in parent else -1
            if node_index > -1:
                parent.remove(parent[node_index])
                if node_index == 0:
                    parent.insert(0, node[0])
                    parent.insert(1, node[1])
                else:
                    parent.insert(node_index, node[1])
                    parent.insert(node_index, node[0])
                node = parent
        else:
            parent_index = node.label().find(parent_char)
            if parent_index != -1:
                node.set_label(node.label()[:parent_index])

            if expand_unary:
                unary_index = node.label().find(unary_char)
                if unary_index != -1:
                    new_node = Tree(node.label()[unary_index + 1 :], [child for child in node])
                    node.set_label(node.label()[:unary_index])
                    node[0:] = [new_node]

        for child in node:
            node_list.append((child, node))


def processing_punctuation_v2(
    tree: Tree,
    left_puncts: Set[str],
    right_puncts: Set[str],
    pair_map: Dict[str, str],
) -> Tree:
    """Group punctuation children into binary '@' constituents before head-driven binarization."""
    node_list = [(tree, tree.label())]

    while node_list:
        node, label = node_list.pop(0)
        if not isinstance(node, Tree):
            continue

        i = 0
        while i < len(node):
            if len(node) <= 2:
                for child in node:
                    if isinstance(child, Tree) and child.height() > 2:
                        node_list.append((child, child.label()))
                break

            child = node[i]
            right_siblings = [node[j] for j in range(i + 1, len(node))]
            left_siblings = [node[j] for j in range(0, i)]

            if isinstance(child, Tree) and child.height() == 2:
                child_word = child.leaves()[0]
                child_label = child.label()
                new_label = label if label.startswith("@") else "@" + label

                is_left_punct = child_word in left_puncts or child_label in left_puncts
                is_right_punct = child_word in right_puncts or child_label in right_puncts

                # Case 1: Left punctuation or sentence-initial right punctuation (attach rightward)
                if (is_left_punct or (i == 0 and is_right_punct)) and right_siblings:
                    target_right = pair_map.get(child_word) or pair_map.get(child_label)
                    match_idx = -1

                    # Priority 1: Find explicit matching closing symbol (e.g., matching brackets)
                    if is_left_punct and target_right:
                        for idx, rs in enumerate(right_siblings):
                            if rs.leaves()[0] == target_right or rs.label() == target_right:
                                match_idx = idx
                                break

                    # Priority 2: Otherwise pack up to the first subsequent right punctuation
                    if match_idx == -1:
                        num_to_pack = len(right_siblings)
                        for idx, rs in enumerate(right_siblings):
                            rs_word = rs.leaves()[0]
                            rs_label = rs.label()
                            if (rs_word in right_puncts or rs_label in right_puncts) and idx == 0:
                                continue
                            if rs_word in right_puncts or rs_label in right_puncts:
                                num_to_pack = idx
                                break
                    else:
                        num_to_pack = match_idx + 1

                    to_pack_list = [node.pop(i + 1) for _ in range(num_to_pack)]
                    if len(to_pack_list) == 1:
                        new_right = to_pack_list[0]
                    else:
                        new_right = Tree(new_label, to_pack_list)

                    if i == 0 and len(node) == 1:
                        node.append(new_right)
                        if isinstance(new_right, Tree):
                            node_list.insert(0, (new_right, new_right.label()))
                    else:
                        new_node = Tree(new_label, [child, new_right])
                        while len(node) > i:
                            node.pop(i)
                        node.append(new_node)
                        for sibling in right_siblings[num_to_pack:]:
                            node.append(sibling)
                        node_list.insert(0, (new_node, new_node.label()))

                # Case 2: Regular right punctuation (attach leftward)
                elif is_right_punct and left_siblings:
                    if len(left_siblings) == 1:
                        new_left = left_siblings[0]
                    else:
                        new_left = Tree(new_label, left_siblings)
                        node_list.append((new_left, new_left.label()))

                    if len(right_siblings) == 0 and len(node) == len(left_siblings) + 1:
                        while node:
                            node.pop()
                        node.append(new_left)
                        node.append(child)
                    else:
                        new_node = Tree(new_label, [new_left, child])
                        for _ in range(i + 1):
                            node.pop(0)
                        node.insert(0, new_node)
                        i = 0
                        continue

            if isinstance(child, Tree) and child.height() > 2:
                node_list.append((child, child.label()))
            i += 1

    return tree


def processing_punctuation_english(tree: Tree) -> Tree:
    """Apply English punctuation grouping rules in-place."""
    return processing_punctuation_v2(tree, LEFT_PUNCT_EN, RIGHT_PUNCT_EN, PAIR_MAP_EN)


def processing_punctuation_chinese(tree: Tree) -> Tree:
    """Apply Chinese (CTB) punctuation grouping rules in-place."""
    return processing_punctuation_v2(tree, LEFT_PUNCT_ZH, RIGHT_PUNCT_ZH, PAIR_MAP_ZH)


def processing_punctuation_french(tree: Tree) -> Tree:
    """Apply French (FTB) punctuation grouping rules in-place."""
    return processing_punctuation_v2(tree, LEFT_PUNCT_FR, RIGHT_PUNCT_FR, PAIR_MAP_FR)


def process_punctuation(tree: Tree, language: str) -> Tree:
    """Dispatch language-specific punctuation handling for 'en', 'zh'/'cn', or 'fr'."""
    lang = language.lower()
    if lang == "en":
        return processing_punctuation_english(tree)
    if lang in ("zh", "cn"):
        return processing_punctuation_chinese(tree)
    if lang == "fr":
        return processing_punctuation_french(tree)
    raise ValueError(f"Unsupported language for punctuation processing: {language}")


def remove_unary(tree: Tree) -> None:
    """Collapse unary chains in-place using NLTK's C-backed collapse_unary."""
    if isinstance(tree, Tree):
        tree.collapse_unary(collapsePOS=True, collapseRoot=False, joinChar="+")

def binarize_tree_head_driven(
    tree: Tree,
    find_head: HeadFinderFn,
    head_stats: Optional[List[Tuple[int, int]]] = None,
    collapse_unary_chains: bool = True,
) -> Tree:
    """Binarize a constituency tree around predicted head children (head-outward binarization).

    Args:
        tree: NLTK Tree to binarize in-place (typically after punctuation grouping).
        find_head: Callable(child_nodes, parent_label) -> 1-based head index.
        head_stats: Optional list to record (head_pos, num_children) tuples.
        collapse_unary_chains: If True, collapse unary chains with '+' after binarization.
    """
    node_list: List[Tuple[Tree, str]] = [(tree, tree.label())]

    while node_list:
        node, _ = node_list.pop()
        if not isinstance(node, Tree):
            continue

        original_label = node.label()
        if node.height() > 2:
            for child in node:
                if isinstance(child, Tree) and child.height() > 2:
                    node_list.append((child, child.label()))

            if len(node) > 2:
                num_children = len(node)
                cur_node = node
                node_copy = node.copy()

                head = int(find_head(list(node), original_label))
                # Clamp head index to valid binarization range [1, num_children - 1]
                if head <= 0:
                    head = 1
                if head >= num_children:
                    head = num_children - 1

                if head_stats is not None:
                    head_stats.append((head, num_children))

                new_label = original_label if original_label.startswith("@") else "@" + original_label

                # Factor right-side modifiers outside-in
                for _ in range(head, num_children - 1):
                    new_node = Tree(new_label, [])
                    cur_node[0:] = [new_node, node_copy.pop()]
                    cur_node = new_node

                # Factor left-side modifiers outside-in
                if head > 1:
                    for _ in range(1, head):
                        new_node = Tree(new_label, [])
                        cur_node[0:] = [node_copy.pop(0), new_node]
                        cur_node = new_node

                cur_node[0:] = [child for child in node_copy]

    if collapse_unary_chains:
        remove_unary(tree)
    return tree
