import ch.qos.logback.classic.Level;
import ch.qos.logback.classic.Logger;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.openlca.core.database.Derby;
import org.openlca.core.database.IDatabase;
import org.openlca.core.database.LocationDao;
import org.openlca.core.database.ProcessDao;
import org.openlca.core.math.SystemCalculator;
import org.openlca.core.matrix.ProductSystemBuilder;
import org.openlca.core.matrix.format.MatrixReader;
import org.openlca.core.matrix.solvers.Factorization;
import org.openlca.core.matrix.solvers.NativeSolver;
import org.openlca.core.model.CalculationSetup;
import org.openlca.core.model.ImpactMethod;
import org.openlca.core.model.Process;
import org.openlca.core.model.ProductSystem;
import org.openlca.core.results.UpstreamNode;
import org.openlca.core.results.UpstreamTree;
import org.openlca.core.results.providers.FactorizationSolver;
import org.openlca.nativelib.Module;
import org.openlca.nativelib.NativeLib;
import org.slf4j.LoggerFactory;

/**
 * Times upstream trees in olca-core with one native library, and compares the trees of two. It
 * prints counts, times and relative differences, and nothing else from the database.
 *
 * <pre>
 *   time DATABASE LIBRARY_FOLDER METHOD_UUID REPETITIONS TREES_FILE
 *       a line for each tree: repetition, tree, processes, nodes, solves, then the seconds of the
 *       calculation, of the tree, and of the solves of the tree
 *   compare TREES_FILE TREES_FILE
 *   unzip DATABASE.zolca DATABASE
 * </pre>
 */
public class UpstreamTreeTiming {

    static final int TREES = 10;
    static final int SMALLEST_SYSTEM = 100; // processes

    // The defaults of openLCA's dialog for the export of a tree: 5 levels, 1e-5 percent
    static final int LEVELS = 5;
    static final double SMALLEST_SHARE = 1e-7;

    // Rounding can put a node this close to SMALLEST_SHARE on either side of it
    static final double SHARE_TOLERANCE = 1e-6;
    static final double RESULT_TOLERANCE = 1e-9;

    public static void main(String[] args) throws IOException {
        // olca-core logs what it calculates at the level INFO
        ((Logger) LoggerFactory.getLogger(Logger.ROOT_LOGGER_NAME)).setLevel(Level.WARN);
        if (args.length == 6 && args[0].equals("time")) {
            time(new File(args[1]), new File(args[2]), args[3], Integer.parseInt(args[4]), new File(args[5]));
        } else if (args.length == 3 && args[0].equals("compare")) {
            compare(new File(args[1]), new File(args[2]));
        } else if (args.length == 3 && args[0].equals("unzip")) {
            Derby.unzip(new File(args[2]), new File(args[1]));
        } else {
            stop("the arguments are at the top of UpstreamTreeTiming.java");
        }
    }

    static void time(File database, File library, String method, int repetitions, File trees)
            throws IOException {
        NativeLib.loadFrom(library);
        if (!NativeLib.isLoaded(Module.UMFPACK))
            stop("the library did not load, or has no sparse solver");
        try (var db = new Derby(database);
                var out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(trees)))) {
            var impacts = db.get(ImpactMethod.class, method);
            if (impacts == null)
                stop("the method is not in the database");
            var systems = systems(db);
            time(db, systems.get(0), impacts); // warms up the Java machine
            for (int repetition = 1; repetition <= repetitions; repetition++) {
                for (int i = 0; i < systems.size(); i++) {
                    var timed = time(db, systems.get(i), impacts);
                    System.out.printf("%d\t%d\t%s%n", repetition, i, timed.line);
                    if (repetition == repetitions)
                        write(timed.nodes, out);
                }
            }
        }
    }

    record Timed(List<Node> nodes, String line) {
    }

    /** Calculates a system and expands its tree. A result keeps its solutions, so each call makes a
     * new one. */
    static Timed time(IDatabase db, ProductSystem system, ImpactMethod method) {
        var solver = new TimedSolver();
        long start = System.nanoTime();
        var result = new SystemCalculator(db).withSolver(solver)
                .calculateLazy(CalculationSetup.of(system).withImpactMethod(method));
        long calculated = System.nanoTime();
        if (!(result.provider() instanceof FactorizationSolver))
            stop("olca-core did not calculate with a factorization");

        int solvesBefore = solver.solves;
        long solvingBefore = solver.nanoseconds;
        var impact = result.impactIndex().content().stream()
                .min(Comparator.comparing(category -> category.refId)).orElseThrow();
        var nodes = new ArrayList<Node>();
        var upstream = UpstreamTree.of(result.provider(), impact);
        visit(upstream, upstream.root, 0, nodes);
        long expanded = System.nanoTime();

        var line = String.format("%d\t%d\t%d\t%.6f\t%.6f\t%.6f", result.techIndex().size(), nodes.size(),
                solver.solves - solvesBefore, (calculated - start) * 1e-9, (expanded - calculated) * 1e-9,
                (solver.nanoseconds - solvingBefore) * 1e-9);
        result.dispose();
        return new Timed(nodes, line);
    }

    /** Visits the nodes that openLCA's Excel export writes: with a result, on at most LEVELS levels
     * under the root, and with at least SMALLEST_SHARE of the total. Like the export, it also asks
     * for the children of the nodes on the last level. */
    static void visit(UpstreamTree tree, UpstreamNode node, int level, List<Node> visited) {
        visited.add(new Node(level, node.provider().providerId(), node.result()));
        double smallest = SMALLEST_SHARE * Math.abs(tree.root.result());
        for (var child : tree.childs(node)) {
            double size = Math.abs(child.result());
            if (level < LEVELS && size > 0 && size >= smallest)
                visit(tree, child, level + 1, visited);
        }
    }

    /** Product systems of ten Swiss processes, linked with openLCA's default settings, not saved. */
    static List<ProductSystem> systems(IDatabase db) {
        var switzerland = new LocationDao(db).getDescriptors().stream()
                .filter(location -> "CH".equals(location.code)).map(location -> location.id).findFirst();
        if (switzerland.isEmpty())
            stop("the database has no location CH");
        var processes = new ProcessDao(db).getDescriptors().stream()
                .filter(process -> switzerland.get().equals(process.location))
                .sorted(Comparator.comparing(process -> process.refId)).toList();
        var systems = new ArrayList<ProductSystem>();
        for (int i = 0; i < TREES; i++) {
            ProductSystem system = null;
            for (int at = i * processes.size() / TREES; system == null; at++) {
                if (at == processes.size())
                    stop("the database has too few large systems");
                var built = new ProductSystemBuilder(db).build(db.get(Process.class, processes.get(at).id));
                if (built.processes.size() >= SMALLEST_SYSTEM)
                    system = built;
            }
            systems.add(system);
        }
        return systems;
    }

    /** openLCA's solver, with a count and the time of the solves with a factorization. */
    static class TimedSolver extends NativeSolver {
        int solves;
        long nanoseconds;

        @Override
        public Factorization factorize(MatrixReader matrix) {
            var factorization = super.factorize(matrix);
            return new Factorization() {
                @Override
                public int size() {
                    return factorization.size();
                }

                @Override
                public double[] solve(double[] b) {
                    long start = System.nanoTime();
                    var x = factorization.solve(b);
                    nanoseconds += System.nanoTime() - start;
                    solves++;
                    return x;
                }

                @Override
                public void dispose() {
                    factorization.dispose();
                }

                @Override
                public boolean isDisposed() {
                    return factorization.isDisposed();
                }
            };
        }
    }

    record Node(int level, long process, double result) {
    }

    static void write(List<Node> nodes, DataOutputStream out) throws IOException {
        out.writeInt(nodes.size());
        for (var node : nodes) {
            out.writeInt(node.level);
            out.writeLong(node.process);
            out.writeDouble(node.result);
        }
    }

    /** The result of each node, by the processes on the way to it. */
    static Map<List<Long>, Double> read(DataInputStream in) throws IOException {
        var results = new HashMap<List<Long>, Double>();
        var path = new ArrayList<Long>();
        for (int left = in.readInt(); left > 0; left--) {
            int level = in.readInt();
            path.subList(level, path.size()).clear();
            path.add(in.readLong());
            if (results.put(List.copyOf(path), in.readDouble()) != null)
                stop("two nodes have the same path");
        }
        return results;
    }

    static void compare(File one, File other) throws IOException {
        int nodes = 0;
        int atTheShare = 0;
        double largest = 0;
        try (var in = new DataInputStream(new BufferedInputStream(new FileInputStream(one)));
                var inOther = new DataInputStream(new BufferedInputStream(new FileInputStream(other)))) {
            for (int i = 0; i < TREES; i++) {
                var results = read(in);
                var others = read(inOther);
                double total = results.entrySet().stream().filter(node -> node.getKey().size() == 1)
                        .mapToDouble(node -> Math.abs(node.getValue())).findFirst().orElse(0);
                if (total == 0)
                    stop("tree " + i + " is empty");
                for (var node : results.entrySet()) {
                    var result = others.remove(node.getKey());
                    if (result == null) {
                        atTheShare += onlyInOne(node.getValue(), total, i);
                    } else {
                        nodes++;
                        largest = Math.max(largest, Math.abs(node.getValue() - result) / total);
                    }
                }
                for (var result : others.values())
                    atTheShare += onlyInOne(result, total, i);
            }
        }
        if (!(largest <= RESULT_TOLERANCE))
            stop(String.format("the results of a node differ by %.0e of the total", largest));
        System.out.printf("%d nodes in both, largest difference of a result %.0e of the total, "
                + "%d nodes at the limit of the share in only one%n", nodes, largest, atTheShare);
    }

    static int onlyInOne(double result, double total, int tree) {
        if (Math.abs(Math.abs(result) / total / SMALLEST_SHARE - 1) > SHARE_TOLERANCE)
            stop("tree " + tree + " has a node with one library that it doesn't have with the other");
        return 1;
    }

    static void stop(String reason) {
        System.err.println(reason);
        System.exit(1);
    }
}
