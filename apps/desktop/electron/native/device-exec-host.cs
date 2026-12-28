// Git Bash can replace a process by starting a child and exiting, breaking the
// parent chain. Put this host into its own job *before* launching Bash. Only
// the host holds the job handle, so stopping it also stops those descendants.
using System;
using System.Runtime.InteropServices;
using System.Text;

internal static class DeviceExecHost
{
    [StructLayout(LayoutKind.Sequential)]
    private struct BasicLimits
    {
        public long ProcessTime, JobTime;
        public uint LimitFlags;
        public UIntPtr MinWorkingSet, MaxWorkingSet;
        public uint ActiveProcesses;
        public UIntPtr Affinity;
        public uint Priority, Scheduling;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExtendedLimits
    {
        public BasicLimits Basic;
        public ulong Reads, Writes, Other, ReadBytes, WrittenBytes, OtherBytes;
        public UIntPtr ProcessMemory, JobMemory, PeakProcessMemory, PeakJobMemory;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct StartupInfo
    {
        public int Size;
        public IntPtr Reserved, Desktop, Title;
        public int X, Y, Width, Height, Columns, Rows, Fill, Flags;
        public short Show, ReservedSize;
        public IntPtr ReservedData, Input, Output, Error;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ProcessInfo
    {
        public IntPtr Process, Thread;
        public uint ProcessId, ThreadId;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateJobObject(IntPtr attributes, string name);
    [DllImport("kernel32.dll")]
    private static extern bool SetInformationJobObject(IntPtr job, int kind, ref ExtendedLimits limits, int size);
    [DllImport("kernel32.dll")]
    private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll")]
    private static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll")]
    private static extern IntPtr GetStdHandle(int kind);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    private static extern bool CreateProcess(string file, StringBuilder commandLine, IntPtr processAttributes,
        IntPtr threadAttributes, bool inherit, int flags, IntPtr environment, string directory,
        ref StartupInfo startup, out ProcessInfo child);
    [DllImport("kernel32.dll")]
    private static extern uint WaitForSingleObject(IntPtr handle, uint timeout);
    [DllImport("kernel32.dll")]
    private static extern bool GetExitCodeProcess(IntPtr process, out int code);

    private static bool KillOnClose(IntPtr job, bool enabled)
    {
        ExtendedLimits limits = new ExtendedLimits();
        limits.Basic.LimitFlags = enabled ? 0x2000u : 0u; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        return SetInformationJobObject(job, 9, ref limits, Marshal.SizeOf(typeof(ExtendedLimits)));
    }

    private static int Main(string[] args)
    {
        if (args.Length != 3 || (args[1] != "-c" && args[1] != "-lc")) return 127;
        IntPtr job = CreateJobObject(IntPtr.Zero, null);
        if (job == IntPtr.Zero || !KillOnClose(job, true) || !AssignProcessToJobObject(job, GetCurrentProcess()))
        {
            Console.Error.WriteLine("Could not start a Windows job for this command.");
            return 127;
        }

        // Remove just this executable's argv[0]. Forward Node's original quoting,
        // including embedded quotes, newlines and backslashes, to Git Bash.
        string raw = Environment.CommandLine;
        int end = raw[0] == '"' ? raw.IndexOf('"', 1) + 1 : raw.IndexOf(' ');
        StringBuilder command = new StringBuilder(raw.Substring(end).TrimStart(' '));
        StartupInfo startup = new StartupInfo();
        startup.Size = Marshal.SizeOf(typeof(StartupInfo));
        startup.Flags = 0x100; // STARTF_USESTDHANDLES
        startup.Input = GetStdHandle(-10);
        startup.Output = GetStdHandle(-11);
        startup.Error = GetStdHandle(-12);
        ProcessInfo child;
        int code;
        const int CreateNoWindow = 0x08000000;
        if (!CreateProcess(args[0], command, IntPtr.Zero, IntPtr.Zero, true, CreateNoWindow,
                IntPtr.Zero, null, ref startup, out child) ||
            WaitForSingleObject(child.Process, uint.MaxValue) != 0 || !GetExitCodeProcess(child.Process, out code))
        {
            Console.Error.WriteLine("Could not run the Git Bash command.");
            return 127;
        }

        // Normal shell exit is not cancellation: keep background jobs alive.
        // The OS closes our job, process and thread handles as the host exits.
        return KillOnClose(job, false) ? code : 127;
    }
}
