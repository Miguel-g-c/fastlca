//! The postorder of the assembly tree: `amd_postorder.c` and `amd_post_tree.c`.
//!
//! Part of the port of SuiteSparse AMD, under the terms at the top of `amd.rs`.

use super::{EMPTY, Int, Ints};

/// `amd_postorder`: a postorder of the assembly tree in which the largest child of each
/// node comes last. `order[e]` = the position of element e, EMPTY for what is not one.
#[allow(clippy::too_many_arguments)]
pub(super) fn postorder(
    nn: Int,
    parent: &Ints,
    nv: &Ints,
    fsize: &Ints,
    order: &mut Ints,
    child: &mut Ints,
    sibling: &mut Ints,
    stack: &mut Ints,
) {
    for j in 0..nn {
        child[j] = EMPTY;
        sibling[j] = EMPTY;
    }

    // the children of each node, in increasing order
    for j in (0..nn).rev() {
        if nv[j] > 0 {
            let p = parent[j];
            if p != EMPTY {
                sibling[j] = child[p];
                child[p] = j;
            }
        }
    }

    // the largest child goes to the end of its list
    for i in 0..nn {
        if nv[i] > 0 && child[i] != EMPTY {
            let mut fprev = EMPTY;
            let mut maxfrsize = EMPTY;
            let mut bigfprev = EMPTY;
            let mut bigf = EMPTY;
            let mut f = child[i];
            while f != EMPTY {
                let frsize = fsize[f];
                if frsize >= maxfrsize {
                    maxfrsize = frsize;
                    bigfprev = fprev;
                    bigf = f;
                }
                fprev = f;
                f = sibling[f];
            }

            let fnext = sibling[bigf];
            if fnext != EMPTY {
                // not the last already
                if bigfprev == EMPTY {
                    child[i] = fnext;
                } else {
                    sibling[bigfprev] = fnext;
                }
                sibling[bigf] = EMPTY;
                sibling[fprev] = bigf;
            }
        }
    }

    for i in 0..nn {
        order[i] = EMPTY;
    }
    let mut k = 0;
    for i in 0..nn {
        if parent[i] == EMPTY && nv[i] > 0 {
            k = post_tree(i, k, child, sibling, order, stack);
        }
    }
}

/// `amd_post_tree`: numbers the tree under `root` in postorder from k, with a stack in
/// place of recursion. Returns the next number. Empties `child`.
fn post_tree(
    root: Int,
    mut k: Int,
    child: &mut Ints,
    sibling: &Ints,
    order: &mut Ints,
    stack: &mut Ints,
) -> Int {
    let mut head: Int = 0;
    stack[0] = root;

    while head >= 0 {
        let i = stack[head];
        if child[i] != EMPTY {
            // the children of i are not ordered yet: push them so that the first is on top
            let mut f = child[i];
            while f != EMPTY {
                head += 1;
                f = sibling[f];
            }
            let mut h = head;
            f = child[i];
            while f != EMPTY {
                stack[h] = f;
                h -= 1;
                f = sibling[f];
            }
            // next time i is on top, it is ordered
            child[i] = EMPTY;
        } else {
            head -= 1;
            order[i] = k;
            k += 1;
        }
    }
    k
}
