// The sparse calls of libfastlca_openlca at a real size, through olca-core's Java API, the way
// olca-core makes them. Run by in_container.sh with the library in place:
//   java --enable-native-access=ALL-UNNAMED -cp <olca-core classes and dependencies> SparseCheck.java
//
// For each synthetic technology matrix (fixed seed): NativeSolver.solve (umfSolve) for two
// demands, then NativeSolver.factorize (createSparseFactorization) and six solves on it
// (solveSparseFactorization). Each solution must have max|A x - b| / max|b| <= 1e-10.
// At the small size the first solution is compared with olca-core's JavaSolver (dense
// LU): max|x - x_java| / max|x_java| <= 1e-12. The last line starts with "sparse result:";
// the exit status is 0 only when every check passed.

import java.util.Random;
import org.openlca.core.DataDir;
import org.openlca.core.matrix.format.CscMatrix;
import org.openlca.core.matrix.format.HashPointMatrix;
import org.openlca.core.matrix.solvers.JavaSolver;
import org.openlca.core.matrix.solvers.NativeSolver;
import org.openlca.core.matrix.solvers.SparseFactorization;
import org.openlca.nativelib.Module;
import org.openlca.nativelib.NativeLib;

public class SparseCheck {

    static final double RESIDUAL_TOL = 1e-10;
    static final double JAVA_TOL = 1e-12;
    static final int[] SIZES = {2_000, 20_000};
    static final int JAVA_MAX_SIZE = 2_000;

    public static void main(String[] args) {
        NativeLib.loadFrom(DataDir.get().root());
        if (!NativeLib.isLoaded(Module.UMFPACK)) {
            System.out.println("sparse result: not run, no native library with the module umfpack: FAILED");
            System.exit(1);
        }
        boolean ok = true;
        double worst = 0;
        int solves = 0;
        for (int n : SIZES) {
            var a = technologyMatrix(n, 42 + n);
            var csc = a.pack();
            var solver = new NativeSolver();
            var rnd = new Random(7 + n);
            double largest = 0;

            // umfSolve: one demand, then another on the same matrix
            var x0 = solver.solve(a, 0, 1.0);
            largest = Math.max(largest, residual(csc, x0, unit(n, 0, 1.0)));
            int k = n / 2;
            largest = Math.max(largest, residual(csc, solver.solve(a, k, 2.5), unit(n, k, 2.5)));

            // createSparseFactorization and six solves on it
            var f = solver.factorize(a);
            if (!(f instanceof SparseFactorization)) {
                System.out.println("sparse " + n + ": the factorization is " + f.getClass().getSimpleName()
                        + ", not the sparse one: FAILED");
                ok = false;
                f.dispose();
                continue;
            }
            for (int j = 0; j < 3; j++) {
                int i = rnd.nextInt(n);
                largest = Math.max(largest, residual(csc, f.solve(i, 1.0), unit(n, i, 1.0)));
            }
            for (int j = 0; j < 3; j++) {
                var b = new double[n];
                for (int i = 0; i < n; i++)
                    b[i] = rnd.nextDouble() * 2 - 1;
                largest = Math.max(largest, residual(csc, f.solve(b), b));
            }
            f.dispose();
            solves += 8;

            var line = new StringBuilder("sparse " + n + ": " + csc.values.length + " entries, umfSolve 2, "
                    + "createSparseFactorization 1, solveSparseFactorization 6, largest residual "
                    + String.format("%.2e (tolerance %.0e)", largest, RESIDUAL_TOL));
            boolean pass = largest <= RESIDUAL_TOL;
            if (n <= JAVA_MAX_SIZE) {
                var xj = new JavaSolver().solve(a, 0, 1.0);
                double diff = 0, scale = 0;
                for (int i = 0; i < n; i++) {
                    diff = Math.max(diff, Math.abs(x0[i] - xj[i]));
                    scale = Math.max(scale, Math.abs(xj[i]));
                }
                line.append(", against JavaSolver ").append(String.format("%.2e", diff / scale))
                        .append(String.format(" (tolerance %.0e)", JAVA_TOL));
                pass &= diff / scale <= JAVA_TOL;
            }
            System.out.println(line + (pass ? "" : ": FAILED"));
            ok &= pass;
            worst = Math.max(worst, largest);
        }
        System.out.println("sparse result: " + SIZES.length + " matrices, " + solves + " solves, largest residual "
                + String.format("%.2e", worst) + (ok ? ": OK" : ": FAILED"));
        System.exit(ok ? 0 : 1);
    }

    /// 1 on the diagonal (each process makes its product), and 3 inputs per column from
    /// other processes, together less than 0.9: diagonally dominant by column, with cycles.
    static HashPointMatrix technologyMatrix(int n, long seed) {
        var rnd = new Random(seed);
        var a = new HashPointMatrix(n, n);
        for (int j = 0; j < n; j++) {
            a.set(j, j, 1.0);
            for (int e = 0; e < 3; e++) {
                int i = rnd.nextInt(n);
                if (i != j)
                    a.set(i, j, -0.3 * rnd.nextDouble());
            }
        }
        return a;
    }

    static double[] unit(int n, int i, double v) {
        var b = new double[n];
        b[i] = v;
        return b;
    }

    /// max|A x - b| / max|b|
    static double residual(CscMatrix a, double[] x, double[] b) {
        var r = new double[a.rows];
        for (int j = 0; j < a.columns; j++)
            for (int p = a.columnPointers[j]; p < a.columnPointers[j + 1]; p++)
                r[a.rowIndices[p]] += a.values[p] * x[j];
        double num = 0, den = 0;
        for (int i = 0; i < r.length; i++) {
            num = Math.max(num, Math.abs(r[i] - b[i]));
            den = Math.max(den, Math.abs(b[i]));
        }
        return num / den;
    }
}
