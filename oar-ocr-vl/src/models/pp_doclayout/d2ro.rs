//! PP-DocLayoutV4 reading-order decoding (D²RO).
//!
//! Ported from `compute_reading_order` in PaddleX 3.8
//! `layout_analysis/utils.py` (Copyright PaddlePaddle Authors, Apache-2.0):
//! positive successor logits become directed edges, cycles are broken at
//! their weakest edge, each weakly connected component is ordered by Kahn's
//! algorithm with Borda-count tie-breaking on the relative-order scores, and
//! components are ordered by their mean column vote.

/// Reading-order rank of every kept box.
///
/// `queries[k]` is the decoder query of kept box `k`; a query kept under
/// several labels gets a single rank. `relative` and `successor` are the
/// row-major `num_queries x num_queries` logit matrices over all queries.
pub(super) fn reading_order_ranks(
    queries: &[usize],
    relative: &[f32],
    successor: &[f32],
    num_queries: usize,
) -> Vec<usize> {
    if queries.len() <= 1 {
        return vec![0; queries.len()];
    }
    let mut unique = queries.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let sub = |matrix: &[f32]| -> Vec<f32> {
        unique
            .iter()
            .flat_map(|&i| unique.iter().map(move |&j| matrix[i * num_queries + j]))
            .collect()
    };
    let ranks = decode(&sub(relative), &sub(successor), unique.len());
    queries
        .iter()
        .map(|q| ranks[unique.binary_search(q).expect("query is in its own set")])
        .collect()
}

/// `pos[i]` = rank of node `i` for `n x n` relative and successor logits.
fn decode(relative: &[f32], successor: &[f32], n: usize) -> Vec<usize> {
    let mut edges: Vec<(usize, usize, f32)> = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .filter(|&(i, j)| i != j && successor[i * n + j] > 0.0)
        .map(|(i, j)| (i, j, successor[i * n + j]))
        .collect();
    remove_cycles(n, &mut edges);
    let components = connected_components(n, &edges);

    // Numerically stable sigmoid; masked entries reach +-1e4.
    let mut scores: Vec<f32> = relative
        .iter()
        .map(|&x| {
            let e = (-x.abs()).exp();
            if x >= 0.0 {
                1.0 / (1.0 + e)
            } else {
                e / (1.0 + e)
            }
        })
        .collect();
    for i in 0..n {
        scores[i * n + i] = 0.0;
    }
    let votes: Vec<f64> = (0..n)
        .map(|j| (0..n).map(|i| f64::from(scores[i * n + j])).sum())
        .collect();

    let mut ordered: Vec<(f64, Vec<usize>)> = components
        .into_iter()
        .map(|component| {
            let mean =
                component.iter().map(|&node| votes[node]).sum::<f64>() / component.len() as f64;
            let sequence = if component.len() == 1 {
                component
            } else {
                topological_sort(&component, &edges, &scores, n)
            };
            (mean, sequence)
        })
        .collect();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut pos = vec![0; n];
    for (rank, node) in ordered.into_iter().flat_map(|(_, s)| s).enumerate() {
        pos[node] = rank;
    }
    pos
}

/// The first cycle a depth-first search from nodes `0..n` meets, in path
/// order.
fn find_cycle(n: usize, edges: &[(usize, usize, f32)]) -> Option<Vec<usize>> {
    let mut graph = vec![Vec::new(); n];
    for &(i, j, _) in edges {
        graph[i].push(j);
    }
    fn visit(
        vertex: usize,
        graph: &[Vec<usize>],
        visited: &mut [bool],
        on_stack: &mut [bool],
        path: &mut Vec<usize>,
    ) -> Option<Vec<usize>> {
        visited[vertex] = true;
        on_stack[vertex] = true;
        path.push(vertex);
        for &next in &graph[vertex] {
            if !visited[next] {
                if let Some(cycle) = visit(next, graph, visited, on_stack, path) {
                    return Some(cycle);
                }
            } else if on_stack[next] {
                let start = path.iter().position(|&v| v == next).expect("on the path");
                return Some(path[start..].to_vec());
            }
        }
        path.pop();
        on_stack[vertex] = false;
        None
    }
    let (mut visited, mut on_stack) = (vec![false; n], vec![false; n]);
    (0..n).find_map(|node| {
        if visited[node] {
            return None;
        }
        visit(node, &graph, &mut visited, &mut on_stack, &mut Vec::new())
    })
}

/// Removes the weakest edge of the first cycle until the graph is a DAG.
/// Among equally weak edges the first in cycle order goes.
fn remove_cycles(n: usize, edges: &mut Vec<(usize, usize, f32)>) {
    while let Some(cycle) = find_cycle(n, edges) {
        let weakest = (0..cycle.len())
            .filter_map(|k| {
                let (i, j) = (cycle[k], cycle[(k + 1) % cycle.len()]);
                edges.iter().position(|&(a, b, _)| a == i && b == j)
            })
            .fold(None, |best: Option<usize>, index| match best {
                Some(b) if edges[b].2 <= edges[index].2 => Some(b),
                _ => Some(index),
            });
        match weakest {
            Some(index) => {
                edges.remove(index);
            }
            None => break,
        }
    }
}

/// Weakly connected components, each sorted, ordered by their smallest node.
fn connected_components(n: usize, edges: &[(usize, usize, f32)]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for &(i, j, _) in edges {
        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
        if a != b {
            parent[a] = b;
        }
    }
    let mut roots: Vec<usize> = Vec::new();
    let mut components: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        match roots.iter().position(|&r| r == root) {
            Some(k) => components[k].push(i),
            None => {
                roots.push(root);
                components.push(vec![i]);
            }
        }
    }
    components
}

/// Kahn's algorithm over one component, choosing among ready nodes the one
/// with the highest Borda count against the other ready nodes (ties to the
/// smaller node).
fn topological_sort(
    component: &[usize],
    edges: &[(usize, usize, f32)],
    scores: &[f32],
    n: usize,
) -> Vec<usize> {
    let local = |node: usize| component.binary_search(&node).ok();
    let m = component.len();
    let mut in_degree = vec![0usize; m];
    let mut graph = vec![Vec::new(); m];
    for &(i, j, _) in edges {
        if let (Some(a), Some(b)) = (local(i), local(j)) {
            graph[a].push(b);
            in_degree[b] += 1;
        }
    }
    let mut ready: Vec<usize> = (0..m).filter(|&i| in_degree[i] == 0).collect();
    let mut order = Vec::with_capacity(m);
    while !ready.is_empty() {
        let mut best: Option<(usize, f32)> = None;
        for &candidate in &ready {
            let score: f32 = ready
                .iter()
                .filter(|&&other| other != candidate)
                .map(|&other| scores[component[candidate] * n + component[other]])
                .sum();
            best = match best {
                Some((b, s)) if score < s || (score == s && b < candidate) => Some((b, s)),
                _ => Some((candidate, score)),
            };
        }
        let (best, _) = best.expect("ready is not empty");
        ready.retain(|&c| c != best);
        order.push(component[best]);
        for &next in &graph[best] {
            in_degree[next] -= 1;
            if in_degree[next] == 0 {
                ready.push(next);
            }
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::reading_order_ranks as reading_order;

    // Keep these D²RO fixtures in sync across the classic and VL predictors.
    #[test]
    fn d2ro_boundary_ranks() {
        let rank =
            |queries: &[usize], n, rel: &[(usize, usize, f32)], succ: &[(usize, usize, f32)]| {
                let relative = matrix(n, rel, 0.0);
                let successor = matrix(n, succ, 0.0);
                reading_order(queries, &relative, &successor, n)
            };
        // Equal cycle weights drop the first DFS edge, 0 -> 1.
        let cycle = [(0, 1, 2.0), (1, 2, 2.0), (2, 0, 2.0)];
        assert_eq!(rank(&[0, 1, 2], 3, &[], &cycle), [2, 0, 1]);
        // Only the retained subgraph contributes, even with repeated queries.
        assert_eq!(rank(&[0, 2, 0, 2], 3, &[], &cycle), [1, 0, 1, 0]);

        let components = [(0, 1, 1.0), (3, 2, 1.0)];
        let all = [0, 1, 2, 3];
        assert_eq!(rank(&all, 4, &[], &components), [0, 1, 3, 2]);
        assert_eq!(rank(&all, 4, &[(2, 0, 1e-6)], &components), [2, 3, 1, 0]);

        let diagonal = [
            (0, 0, f32::INFINITY),
            (1, 1, f32::NEG_INFINITY),
            (2, 2, 2.0),
        ];
        assert_eq!(rank(&[0, 1, 2], 3, &diagonal, &diagonal), [0, 1, 2]);
        let edges = [
            (0, 2, f32::INFINITY),
            (1, 2, 1.0),
            (0, 1, f32::NAN),
            (1, 0, f32::NEG_INFINITY),
        ];
        let votes = [(0, 1, f32::NEG_INFINITY), (1, 0, f32::INFINITY)];
        assert_eq!(rank(&[0, 1, 2], 3, &votes, &edges), [1, 0, 2]);
        // NaN makes the two ready nodes' scores unordered. VL takes the last.
        assert_eq!(rank(&[0, 1, 2], 3, &[(0, 1, f32::NAN)], &edges), [1, 0, 2]);
    }

    fn matrix(n: usize, entries: &[(usize, usize, f32)], fill: f32) -> Vec<f32> {
        let mut m = vec![fill; n * n];
        for &(i, j, v) in entries {
            m[i * n + j] = v;
        }
        m
    }

    /// A successor chain 2 -> 0 -> 1 orders the nodes along it, whatever the
    /// query numbering.
    #[test]
    fn follows_an_acyclic_successor_chain() {
        let successor = matrix(3, &[(2, 0, 5.0), (0, 1, 5.0)], -5.0);
        let relative = matrix(3, &[], 0.0);
        assert_eq!(decode(&relative, &successor, 3), vec![1, 2, 0]);
    }

    /// The weakest edge of a cycle is dropped: 0 -> 1 -> 2 -> 0 loses 2 -> 0.
    #[test]
    fn breaks_cycles_at_the_weakest_edge() {
        let successor = matrix(3, &[(0, 1, 4.0), (1, 2, 3.0), (2, 0, 1.0)], -5.0);
        let relative = matrix(3, &[], 0.0);
        assert_eq!(decode(&relative, &successor, 3), vec![0, 1, 2]);
    }

    /// Without successor edges inside a component, the Borda count over the
    /// relative scores picks the next node; components are then ordered by
    /// their mean column vote.
    #[test]
    fn breaks_ties_by_borda_count_and_orders_components_by_votes() {
        // Component {0, 1, 2}: 0 -> 2, with 1 also ready. Relative says 1
        // precedes 0, so 1 is read first.
        // Component {3}: relative says everyone precedes 3, so it comes last.
        let successor = matrix(4, &[(0, 2, 2.0)], -5.0);
        let mut relative = matrix(4, &[], 0.0);
        for (i, j, v) in [(1, 0, 3.0), (0, 1, -3.0)] {
            relative[i * 4 + j] = v;
        }
        for i in 0..3 {
            relative[i * 4 + 3] = 6.0;
            relative[3 * 4 + i] = -6.0;
        }
        assert_eq!(decode(&relative, &successor, 4), vec![1, 0, 2, 3]);
    }

    /// Duplicate queries (one query under two labels) share one rank, and the
    /// order matrices are indexed by query, not by kept position.
    #[test]
    fn ranks_kept_boxes_through_their_queries() {
        let n = 5;
        let successor = matrix(n, &[(4, 1, 5.0)], -5.0);
        let relative = matrix(n, &[], 0.0);
        assert_eq!(
            reading_order_ranks(&[1, 4, 1], &relative, &successor, n),
            vec![1, 0, 1]
        );
        assert_eq!(reading_order_ranks(&[3], &relative, &successor, n), vec![0]);
    }
}
