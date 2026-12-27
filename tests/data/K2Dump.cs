// Dumps what the C# K^2 decode produces for saved genomes, as JSON, for the
// Python package's parity tests.
//
//   mono k2dump.exe maze|dual EXP.xml OUT.json [--make N SEED POP.xml] FILE.xml...
//   mono k2dump.exe retina OUT.json [--make N SEED POP.xml] FILE.xml...
//
// --make writes a population of N founders, founder i mutated 30 + 25 i more
// times with K2Genome.Mutate, to POP.xml (K2Genome.WritePopulation) and adds
// it to the files dumped.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Xml;
using Engine;
using K2;
using SharpNeatLib;
using SharpNeatLib.Evolution;

public static class K2Dump
{
    static string R(double v) { return v.ToString("R", CultureInfo.InvariantCulture); }
    static string Ints(int[] a) { return "[" + string.Join(",", Array.ConvertAll(a, x => x.ToString())) + "]"; }
    static string Doubles(IList<double> a)
    {
        var parts = new List<string>();
        foreach (double d in a) parts.Add(R(d));
        return "[" + string.Join(",", parts.ToArray()) + "]";
    }
    static string Points(List<double[]> pts)
    {
        var parts = new List<string>();
        foreach (double[] p in pts) parts.Add(Doubles(p));
        return "[" + string.Join(",", parts.ToArray()) + "]";
    }

    public static int Main(string[] args)
    {
        string task = args[0];
        int at = 1;
        Func<K2Config> makeConfig;
        if (task == "retina") makeConfig = RetinaK2Main.TaskConfig;
        else
        {
            SimulatorExperiment sim = AgentsK2.LoadExperiment(args[at++], 12);
            makeConfig = delegate { return AgentsK2.TaskConfig(sim); };
        }
        string outPath = args[at++];
        var files = new List<string>();
        for (; at < args.Length; at++)
        {
            if (args[at] == "--make")
            {
                int n = int.Parse(args[at + 1]), seed = int.Parse(args[at + 2]);
                string path = args[at + 3];
                at += 3;
                Utilities.SeedAll(seed);
                K2Config cfg = makeConfig();
                GenomeList list = K2Genome.CreateGenomeList(new IdGenerator(), cfg, n);
                for (int i = 0; i < n; i++)
                    for (int m = 0; m < 30 + 25 * i; m++) ((K2Genome)list[i]).Mutate();
                K2Genome.WritePopulation(list, cfg, 0).Save(path);
                files.Add(path);
            }
            else files.Add(args[at]);
        }

        var sb = new StringBuilder();
        sb.Append("{\n\"task\": \"" + task + "\",\n");
        K2Config layoutConfig = makeConfig();
        sb.Append("\"inputs\": " + Points(layoutConfig.Layouts[0].Inputs) + ",\n");
        sb.Append("\"outputs\": " + Points(layoutConfig.Layouts[0].Outputs) + ",\n");
        sb.Append("\"layouts\": [\n");
        for (int k = 0; k < layoutConfig.Layouts.Length; k++)
        {
            K2Layout l = layoutConfig.Layouts[k];
            sb.Append("  {\"axes\": \"" + l.Axes + "\"");
            for (int depth = 0; depth <= 2; depth++)
            {
                sb.Append(", \"in" + depth + "\": " + Ints(l.Attach(l.Inputs, depth)));
                sb.Append(", \"out" + depth + "\": " + Ints(l.Attach(l.Outputs, depth)));
            }
            sb.Append(k + 1 < layoutConfig.Layouts.Length ? "},\n" : "}\n");
        }
        sb.Append("],\n\"genomes\": [\n");

        bool first = true;
        foreach (string file in files)
        {
            K2Config cfg = makeConfig();
            var doc = new XmlDocument();
            doc.Load(file);
            var genomes = new List<K2Genome>();
            if (doc.DocumentElement.Name == "k2-population")
            {
                long generation;
                foreach (IGenome g in K2Genome.ReadPopulation(doc, cfg, out generation)) genomes.Add((K2Genome)g);
            }
            else genomes.Add(K2Genome.Read(doc.DocumentElement, cfg));

            for (int index = 0; index < genomes.Count; index++)
            {
                K2Genome g = genomes[index];
                if (!first) sb.Append(",\n");
                first = false;
                sb.Append("  {\"file\": \"" + Path.GetFileName(file) + "\", \"index\": " + index + ", \"id\": " + g.GenomeId
                    + ", \"shape\": " + g.Shape + ", \"nodes\": " + g.Nodes.Count + ", \"links\": " + g.Links.Count
                    + ", \"longest_path\": " + g.LongestPath() + ", \"decodes\": " + (g.Decodes ? "true" : "false"));
                if (g.Decodes)
                {
                    K2Leaves leaves = g.Compose();
                    K2Layout layout = g.Layout;
                    int[] inLeaf = Array.ConvertAll(layout.Attach(layout.Inputs, leaves.Depth), x => leaves.LeafOf(x));
                    int[] outLeaf = Array.ConvertAll(layout.Attach(layout.Outputs, leaves.Depth), x => leaves.LeafOf(x));
                    var net = (K2Network)g.Decode(null);
                    double[] a = leaves.A.A;
                    // Sums of the pattern: plain, absolute, and weighted by row and by column.
                    double sum = 0.0, abs = 0.0, rows = 0.0, cols = 0.0;
                    int count = leaves.Count;
                    for (int u = 0; u < count; u++)
                        for (int v = 0; v < count; v++)
                        {
                            double x = a[u * count + v];
                            sum += x; abs += Math.Abs(x); rows += (u + 1) * x; cols += (v + 1) * x;
                        }
                    var lengths = new int[leaves.Count];
                    for (int u = 0; u < lengths.Length; u++) lengths[u] = leaves.Digits[u].Length;
                    sb.Append(", \"neurons\": " + leaves.Count + ", \"leaf_depth\": " + leaves.Depth
                        + ", \"digit_lengths\": " + Ints(lengths)
                        + ", \"in_leaf\": " + Ints(inLeaf) + ", \"out_leaf\": " + Ints(outLeaf)
                        + ", \"connections\": " + net.ConnectionCount
                        + ", \"a_sum\": " + R(sum) + ", \"a_abs_sum\": " + R(abs)
                        + ", \"a_row_moment\": " + R(rows) + ", \"a_col_moment\": " + R(cols));

                    var outs = new List<double>();
                    if (task == "retina")
                    {
                        var all = new double[RetinaTask.Readings];
                        RetinaK2Evaluator.Run(net, all);
                        int correct;
                        double fitness = RetinaTask.Score(all, out correct);
                        for (int p = 0; p < RetinaTask.Patterns; p += 8) { outs.Add(all[2 * p]); outs.Add(all[2 * p + 1]); }
                        sb.Append(", \"fitness\": " + R(fitness) + ", \"correct\": " + correct);
                    }
                    else
                    {
                        // 6 control ticks of pseudo-random sensor readings k/1024.
                        net.ClearSignals();
                        long x = g.GenomeId + 1;
                        var signals = new float[layout.Inputs.Count];
                        for (int tick = 0; tick < 6; tick++)
                        {
                            for (int i = 0; i < signals.Length; i++)
                            {
                                x = (x * 1103515245L + 12345L) % 2147483648L;
                                signals[i] = ((x >> 8) % 1024) / 1024.0f;
                            }
                            net.SetInputSignals(signals);
                            net.MultipleSteps(2);
                            for (int j = 0; j < layout.Outputs.Count; j++) outs.Add(net.GetOutput(j));
                        }
                    }
                    sb.Append(", \"net_outputs\": " + Doubles(outs));
                }
                sb.Append("}");
            }
        }
        sb.Append("\n]\n}\n");
        File.WriteAllText(outPath, sb.ToString());
        return 0;
    }
}
