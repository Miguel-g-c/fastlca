//! The elimination on the quotient graph, which gives the order: `amd_2.c`.
//!
//! Part of the port of SuiteSparse AMD, under the terms at the top of `amd.rs`.

use super::postorder::postorder;
use super::{EMPTY, Int, Ints, flip};

/// `clear_flag`: keeps `wflg` in the range where adding n to it cannot overflow, by
/// starting the marks of `w` again.
fn clear_flag(wflg: Int, wbig: Int, w: &mut Ints) -> Int {
    if wflg < 2 || wflg >= wbig {
        for x in w.0.iter_mut() {
            if *x != 0 {
                *x = 1;
            }
        }
        return 2;
    }
    wflg
}

/// `amd_2`: the ordering itself, on the quotient graph in `iw`, and the postorder of its
/// assembly tree. On return `last` is the permutation and `next` its inverse.
///
/// The graph holds variables (rows not yet eliminated) and elements (eliminated pivots,
/// each with the list of the variables it links). Row i lives at `iw[pe[i]..]`: for a
/// variable, `elen[i]` elements then variables, `len[i]` entries in all; for an element,
/// `len[i]` variables. `nv[i]` is the number of rows a supervariable stands for (rows with
/// the same list are merged), 0 once it is merged into another. `degree[i]` is the upper
/// bound of the external degree; the variables of one degree are a doubly linked list
/// (`head`, `next`, `last`). `w` holds marks, compared with `wflg`.
#[allow(clippy::too_many_arguments)]
pub(super) fn amd_2(
    n: Int,
    mut pe: Ints,
    mut iw: Ints,
    mut len: Ints,
    iwlen: Int,
    mut pfree: Int,
    mut nv: Ints,
    mut next: Ints,
    mut last: Ints,
    mut head: Ints,
    mut elen: Ints,
    mut degree: Ints,
    mut w: Ints,
    alpha: f64,
    aggressive: bool,
) {
    // ---- initializations
    let mut me = EMPTY;
    let mut mindeg = 0;
    let mut nel = 0;
    let mut lemax = 0;

    let mut dense = if alpha < 0.0 {
        // only a row linked to every other one
        n - 2
    } else {
        (alpha * f64::from(n).sqrt()) as Int
    };
    dense = dense.max(16);
    dense = dense.min(n);

    for i in 0..n {
        last[i] = EMPTY;
        head[i] = EMPTY;
        next[i] = EMPTY;
        nv[i] = 1;
        w[i] = 1;
        elen[i] = 0;
        degree[i] = len[i];
    }

    let wbig = Int::MAX - n;
    let mut wflg = clear_flag(0, wbig, &mut w);

    // ---- the degree lists; dense and empty rows leave at once
    for i in 0..n {
        let deg = degree[i];
        if deg == 0 {
            // no link: eliminated now, treated as an element
            elen[i] = flip(1);
            nel += 1;
            pe[i] = EMPTY;
            w[i] = 0;
        } else if deg > dense {
            // dense: not an element, a variable without a parent that is ordered last
            nv[i] = 0;
            elen[i] = EMPTY;
            nel += 1;
            pe[i] = EMPTY;
        } else {
            let inext = head[deg];
            if inext != EMPTY {
                last[inext] = i;
            }
            next[i] = inext;
            head[deg] = i;
        }
    }

    // ---- while there are pivots to select
    while nel < n {
        // ---- the pivot: a supervariable of minimum degree
        let mut deg = mindeg;
        while deg < n {
            me = head[deg];
            if me != EMPTY {
                break;
            }
            deg += 1;
        }
        mindeg = deg;

        let inext = next[me];
        if inext != EMPTY {
            last[inext] = EMPTY;
        }
        head[deg] = inext;

        // me stands for pivots nel .. nel + nv[me]
        let elenme = elen[me];
        let mut nvpiv = nv[me];
        nel += nvpiv;

        // ---- the new element: the variables of me and of its elements, once each.
        // A negative nv marks a variable as being in the new element.
        nv[me] = -nvpiv;
        let mut degme = 0;
        let mut pme1;

        let pme2 = if elenme == 0 {
            // no element in me: built in place
            pme1 = pe[me];
            let mut end = pme1 - 1;
            for p in pme1..pme1 + len[me] {
                let i = iw[p];
                let nvi = nv[i];
                if nvi > 0 {
                    degme += nvi;
                    nv[i] = -nvi;
                    end += 1;
                    iw[end] = i;
                    // i leaves its degree list
                    let ilast = last[i];
                    let inext = next[i];
                    if inext != EMPTY {
                        last[inext] = ilast;
                    }
                    if ilast != EMPTY {
                        next[ilast] = inext;
                    } else {
                        head[degree[i]] = inext;
                    }
                }
            }
            end
        } else {
            // built in the free space, iw[pfree..]
            let mut p = pe[me];
            pme1 = pfree;
            let slenme = len[me] - elenme;

            for knt1 in 1..elenme + 2 {
                let e;
                let mut pj;
                let ln;
                if knt1 > elenme {
                    // last: the variables of me itself
                    e = me;
                    pj = p;
                    ln = slenme;
                } else {
                    // an element of me
                    e = iw[p];
                    p += 1;
                    pj = pe[e];
                    ln = len[e];
                }

                for knt2 in 1..ln + 1 {
                    let i = iw[pj];
                    pj += 1;
                    let nvi = nv[i];
                    if nvi > 0 {
                        if pfree >= iwlen {
                            // ---- no room left: compact iw
                            // the two lists being read keep only what is still to read
                            pe[me] = p;
                            len[me] -= knt1;
                            if len[me] == 0 {
                                pe[me] = EMPTY;
                            }
                            pe[e] = pj;
                            len[e] = ln - knt2;
                            if len[e] == 0 {
                                pe[e] = EMPTY;
                            }

                            // the first entry of each list goes to pe, and its place
                            // takes the flipped name of the list
                            for j in 0..n {
                                let pn = pe[j];
                                if pn >= 0 {
                                    pe[j] = iw[pn];
                                    iw[pn] = flip(j);
                                }
                            }

                            let mut psrc = 0;
                            let mut pdst = 0;
                            let pend = pme1 - 1;
                            while psrc <= pend {
                                // the next flipped entry starts a list
                                let j = flip(iw[psrc]);
                                psrc += 1;
                                if j >= 0 {
                                    iw[pdst] = pe[j];
                                    pe[j] = pdst;
                                    pdst += 1;
                                    for _ in 0..len[j] - 1 {
                                        iw[pdst] = iw[psrc];
                                        pdst += 1;
                                        psrc += 1;
                                    }
                                }
                            }

                            // the part of the new element built so far
                            let p1 = pdst;
                            for psrc in pme1..pfree {
                                iw[pdst] = iw[psrc];
                                pdst += 1;
                            }
                            pme1 = p1;
                            pfree = pdst;
                            pj = pe[e];
                            p = pe[me];
                        }

                        degme += nvi;
                        nv[i] = -nvi;
                        iw[pfree] = i;
                        pfree += 1;

                        // i leaves its degree list
                        let ilast = last[i];
                        let inext = next[i];
                        if inext != EMPTY {
                            last[inext] = ilast;
                        }
                        if ilast != EMPTY {
                            next[ilast] = inext;
                        } else {
                            head[degree[i]] = inext;
                        }
                    }
                }

                if e != me {
                    // e is absorbed into me: me is its parent in the tree
                    pe[e] = flip(me);
                    w[e] = 0;
                }
            }

            pfree - 1
        };

        // me is now an element, in iw[pme1..=pme2]
        degree[me] = degme;
        pe[me] = pme1;
        len[me] = pme2 - pme1 + 1;
        // flip(elen[me]) is the degree of the pivot, with its diagonal part
        elen[me] = flip(nvpiv + degme);

        wflg = clear_flag(wflg, wbig, &mut w);

        // ---- scan 1: w[e] - wflg = |Le \ Lme| for every element e of a variable of Lme
        for pme in pme1..pme2 + 1 {
            let i = iw[pme];
            let eln = elen[i];
            if eln > 0 {
                let nvi = -nv[i];
                let wnvi = wflg - nvi;
                for p in pe[i]..pe[i] + eln {
                    let e = iw[p];
                    let we = w[e];
                    // seen already in this scan, or an unabsorbed element seen for the
                    // first time; an absorbed one (0) stays. Without a branch: which of
                    // the two it is cannot be predicted.
                    let first = degree[e] + wnvi;
                    let v = if we >= wflg { we - nvi } else { first };
                    w[e] = if we != 0 { v } else { 0 };
                }
            }
        }

        // ---- scan 2: the degree of each variable i of Lme, and absorption
        for pme in pme1..pme2 + 1 {
            let i = iw[pme];
            let p1 = pe[i];
            let p2 = p1 + elen[i] - 1;
            let mut pn = p1;
            // unsigned, as in the original: the sum may wrap
            let mut hash: u32 = 0;
            let mut deg = 0;

            // the elements of i
            if aggressive {
                for p in p1..p2 + 1 {
                    let e = iw[p];
                    let we = w[e];
                    if we != 0 {
                        let dext = we - wflg;
                        if dext > 0 {
                            deg += dext;
                            iw[pn] = e;
                            pn += 1;
                            hash = hash.wrapping_add(e as u32);
                        } else {
                            // nothing of e is outside me: absorbed (aggressive)
                            pe[e] = flip(me);
                            w[e] = 0;
                        }
                    }
                }
            } else {
                for p in p1..p2 + 1 {
                    let e = iw[p];
                    let we = w[e];
                    if we != 0 {
                        deg += we - wflg;
                        iw[pn] = e;
                        pn += 1;
                        hash = hash.wrapping_add(e as u32);
                    }
                }
            }

            // the elements of i, with me
            elen[i] = pn - p1 + 1;

            // the variables of i: most of the time of AMD goes here
            let p3 = pn;
            let p4 = p1 + len[i];
            for p in p2 + 1..p4 {
                let j = iw[p];
                let nvj = nv[j];
                // kept when it is neither absorbed nor in Lme. Written in any case
                // (pn <= p, so over an entry already read), to avoid a branch.
                let keep = nvj > 0;
                iw[pn] = j;
                pn += Int::from(keep);
                deg += if keep { nvj } else { 0 };
                hash = hash.wrapping_add(if keep { j as u32 } else { 0 });
            }

            if elen[i] == 1 && p3 == pn {
                // ---- mass elimination: i has no link but me, and joins the pivot
                pe[i] = flip(me);
                let nvi = -nv[i];
                degme -= nvi;
                nvpiv += nvi;
                nel += nvi;
                nv[i] = 0;
                elen[i] = EMPTY;
            } else {
                // the degree, still without the size of me
                degree[i] = degree[i].min(deg);

                // me goes first in the list of i: the first variable moves to the end,
                // the first element to where it was
                iw[pn] = iw[p3];
                iw[p3] = iw[p1];
                iw[p1] = me;
                len[i] = pn - p1 + 1;

                // i goes in a hash bucket. The buckets share `head` with the degree
                // lists: an empty degree list holds the flipped head of the bucket, a
                // list that is not empty keeps it in `last` of its first variable.
                let hash = (hash % n as u32) as Int;
                let j = head[hash];
                if j <= EMPTY {
                    next[i] = flip(j);
                    head[hash] = flip(i);
                } else {
                    next[i] = last[j];
                    last[j] = i;
                }
                last[i] = hash;
            }
        }

        degree[me] = degme;

        // ---- new marks in w
        lemax = lemax.max(degme);
        wflg += lemax;
        wflg = clear_flag(wflg, wbig, &mut w);

        // ---- supervariables: variables of Lme with the same list are merged
        for pme in pme1..pme2 + 1 {
            let mut i = iw[pme];
            if nv[i] < 0 {
                // i is a principal variable of Lme: take its hash bucket and empty it
                let hash = last[i];
                let j = head[hash];
                if j == EMPTY {
                    i = EMPTY;
                } else if j < EMPTY {
                    i = flip(j);
                    head[hash] = EMPTY;
                } else {
                    i = last[j];
                    last[j] = EMPTY;
                }

                while i != EMPTY && next[i] != EMPTY {
                    // mark the list of i, without its first element (me)
                    let ln = len[i];
                    let eln = elen[i];
                    for p in pe[i] + 1..pe[i] + ln {
                        w[iw[p]] = wflg;
                    }

                    // every j after i in the bucket
                    let mut jlast = i;
                    let mut j = next[i];
                    while j != EMPTY {
                        let mut ok = len[j] == ln && elen[j] == eln;
                        let mut p = pe[j] + 1;
                        let end = pe[j] + ln;
                        while ok && p < end {
                            if w[iw[p]] != wflg {
                                ok = false;
                            }
                            p += 1;
                        }
                        if ok {
                            // the same list: j is absorbed into i. Both nv are negative
                            // (in Lme) and count their rows.
                            pe[j] = flip(i);
                            nv[i] += nv[j];
                            nv[j] = 0;
                            elen[j] = EMPTY;
                            j = next[j];
                            next[jlast] = j;
                        } else {
                            jlast = j;
                            j = next[j];
                        }
                    }

                    wflg += 1;
                    i = next[i];
                }
            }
        }

        // ---- back to the degree lists; the variables merged away leave the element
        let mut p = pme1;
        let nleft = n - nel;
        for pme in pme1..pme2 + 1 {
            let i = iw[pme];
            let nvi = -nv[i];
            if nvi > 0 {
                nv[i] = nvi;

                // the external degree, with the size of the new element
                let deg = (degree[i] + degme - nvi).min(nleft - nvi);

                let inext = head[deg];
                if inext != EMPTY {
                    last[inext] = i;
                }
                next[i] = inext;
                last[i] = EMPTY;
                head[deg] = i;

                mindeg = mindeg.min(deg);
                degree[i] = deg;

                iw[p] = i;
                p += 1;
            }
        }

        // ---- the element is final
        nv[me] = nvpiv;
        len[me] = p - pme1;
        if len[me] == 0 {
            // nothing left of it: a root of the assembly tree
            pe[me] = EMPTY;
            w[me] = 0;
        }
        if elenme != 0 {
            // not built in place: give back the room of the variables merged away
            pfree = p;
        }
    }

    // ---- postorder
    // pe holds the tree, flipped: the parent of an element, or of a variable merged into
    // an element or into another variable. elen: the size of an element, EMPTY for a
    // variable that is not one. nv: the pivots of an element, 0 for such a variable.
    for i in 0..n {
        pe[i] = flip(pe[i]);
    }
    for i in 0..n {
        elen[i] = flip(elen[i]);
    }

    // a variable merged into a variable merged into ... an element: point it at the element
    for i in 0..n {
        if nv[i] == 0 {
            let mut j = pe[i];
            if j == EMPTY {
                // dense: no parent
                continue;
            }
            while nv[j] == 0 {
                j = pe[j];
            }
            let e = j;
            j = i;
            while nv[j] == 0 {
                let jnext = pe[j];
                pe[j] = e;
                j = jnext;
            }
        }
    }

    // w[e] = k: element e is the k-th in the postorder
    postorder(n, &pe, &nv, &elen, &mut w, &mut head, &mut next, &mut last);

    for k in 0..n {
        head[k] = EMPTY;
        next[k] = EMPTY;
    }
    for e in 0..n {
        let k = w[e];
        if k != EMPTY {
            head[k] = e;
        }
    }

    // the inverse permutation in next: the first pivot of each element ...
    nel = 0;
    for k in 0..n {
        let e = head[k];
        if e == EMPTY {
            break;
        }
        next[e] = nel;
        nel += nv[e];
    }
    // ... then the variables merged into it, just before it; the dense ones last
    for i in 0..n {
        if nv[i] == 0 {
            let e = pe[i];
            if e != EMPTY {
                next[i] = next[e];
                next[e] += 1;
            } else {
                next[i] = nel;
                nel += 1;
            }
        }
    }

    for i in 0..n {
        let k = next[i];
        last[k] = i;
    }
}
