using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;

// A stand-in for any probe binary (git, systemctl, launchctl, gh). Its job is to reproduce the Windows
// hang that `subprocess.run(timeout=)` cannot survive: the direct child is KILLED, but a grandchild it
// started still holds the caller's captured stdout handle, so run()'s post-timeout drain never reaches
// EOF and the caller waits forever.
//
// A stub that only sleeps is useless as a test: killing it closes the pipe and run() returns. The
// grandchild is what keeps the handle open, so it is spawned with an explicit CreateProcess
// bInheritHandles=TRUE — `Process.Start` does not necessarily inherit handles, and a .bat cannot be
// run by CreateProcess at all (which is why this is compiled to a real .exe).
//
// Arguments:
//   --sleep=<ms>   how long the parent (and the grandchild) sleep; default 600000
//   --exit=<code>  exit immediately with <code>, no grandchild (a fast, well-behaved probe)
//   --child        internal: this process IS the grandchild (never spawns another)
// Environment (so a *production* call site — which passes no such flag — can be driven from a test):
//   FAKE_PROBE_MODE=exit:<code>   same as --exit=<code>
//   FAKE_PROBE_MODE=hang          the default shape (a grandchild holding the caller's stdout)
public class FakeProbe {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFO {
        public int cb;
        public string lpReserved;
        public string lpDesktop;
        public string lpTitle;
        public int dwX;
        public int dwY;
        public int dwXSize;
        public int dwYSize;
        public int dwXCountChars;
        public int dwYCountChars;
        public int dwFillAttribute;
        public int dwFlags;
        public short wShowWindow;
        public short cbReserved2;
        public IntPtr lpReserved2;
        public IntPtr hStdInput;
        public IntPtr hStdOutput;
        public IntPtr hStdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_INFORMATION {
        public IntPtr hProcess;
        public IntPtr hThread;
        public int dwProcessId;
        public int dwThreadId;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern bool CreateProcess(string lpApplicationName, string lpCommandLine,
        IntPtr lpProcessAttributes, IntPtr lpThreadAttributes, bool bInheritHandles, uint dwCreationFlags,
        IntPtr lpEnvironment, string lpCurrentDirectory, ref STARTUPINFO lpStartupInfo,
        out PROCESS_INFORMATION lpProcessInformation);

    private const uint CREATE_NO_WINDOW = 0x08000000;

    private static bool Has(string[] args, string flag) {
        for (int i = 0; i < args.Length; i++) {
            if (args[i] == flag) return true;
        }
        return false;
    }

    private static int Value(string[] args, string prefix, int fallback) {
        for (int i = 0; i < args.Length; i++) {
            if (args[i].StartsWith(prefix)) return int.Parse(args[i].Substring(prefix.Length));
        }
        return fallback;
    }

    public static int Main(string[] args) {
        bool isChild = Has(args, "--child");
        bool exitNow = false;
        for (int i = 0; i < args.Length; i++) {
            if (args[i].StartsWith("--exit=")) exitNow = true;
        }
        int code = Value(args, "--exit=", 0);
        int sleepMs = Value(args, "--sleep=", 600000);

        if (!isChild) {
            Console.Out.WriteLine("fake-probe 0.0");
            Console.Out.Flush();
        }
        string mode = Environment.GetEnvironmentVariable("FAKE_PROBE_MODE") ?? "";
        if (mode.StartsWith("exit:")) {
            exitNow = true;
            code = int.Parse(mode.Substring(5));
        }
        if (exitNow) return code;
        if (!isChild) {
            string exe = Process.GetCurrentProcess().MainModule.FileName;
            STARTUPINFO si = new STARTUPINFO();
            si.cb = Marshal.SizeOf(typeof(STARTUPINFO));
            PROCESS_INFORMATION pi;
            bool ok = CreateProcess(exe, "\"" + exe + "\" --child --sleep=" + sleepMs,
                IntPtr.Zero, IntPtr.Zero, true, CREATE_NO_WINDOW, IntPtr.Zero, null, ref si, out pi);
            if (!ok) {
                Console.Error.WriteLine("fake-probe: grandchild spawn failed " + Marshal.GetLastWin32Error());
                Console.Error.Flush();
                return 97;
            }
            Console.Error.WriteLine("fake-probe: grandchild pid " + pi.dwProcessId);
            Console.Error.Flush();
        }
        Thread.Sleep(sleepMs);
        return 0;
    }
}
