/**
 * Route Pi's read/bash/edit/write tools into a Docker container.
 *
 * Pi runs on the host; every tool operation becomes `docker exec` in the
 * container named by PI_DOCKER_CONTAINER. There is no host fallback: if the
 * container is not set or not running, the extension throws at load time and
 * Pi refuses to start. Load it with --no-builtin-tools so only these exist.
 *
 * Environment:
 *   PI_DOCKER_CONTAINER  container name or id (required)
 *   PI_DOCKER_WORKDIR    working directory inside the container (default /testbed)
 *   PI_DOCKER_PRELUDE    shell prefix for bash commands, e.g. conda activation
 *   PI_DOCKER_BIN        docker CLI (default "docker")
 *
 * Host environment variables are never forwarded into the container: docker
 * exec only passes variables given with -e, and none are.
 */
import { execFileSync, spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { realpathSync } from "node:fs";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
  type BashOperations,
  createBashTool,
  createEditTool,
  createReadTool,
  createWriteTool,
  type EditOperations,
  type ReadOperations,
  type WriteOperations,
} from "@earendil-works/pi-coding-agent";

const quote = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`;

export interface DockerTarget {
  bin: string;
  container: string;
  workdir: string;
  prelude: string;
  /** Host directories Pi resolves paths against; mapped onto workdir. */
  hostRoots: string[];
}

/**
 * Pi resolves tool paths against its own (host) working directory. Map that
 * prefix onto the container workdir; other absolute paths are container paths.
 */
export function toContainer(t: DockerTarget, p: string): string {
  for (const root of t.hostRoots) {
    if (p === root) return t.workdir;
    if (p.startsWith(root + "/")) return t.workdir + p.slice(root.length);
  }
  return p;
}

export function targetFromEnv(env: NodeJS.ProcessEnv): DockerTarget {
  const container = env.PI_DOCKER_CONTAINER;
  if (!container) throw new Error("PI_DOCKER_CONTAINER is not set; refusing to run tools on the host");
  const workdir = env.PI_DOCKER_WORKDIR || "/testbed";
  if (!workdir.startsWith("/")) throw new Error("PI_DOCKER_WORKDIR must be an absolute container path");
  return { bin: env.PI_DOCKER_BIN || "docker", container, workdir, prelude: env.PI_DOCKER_PRELUDE || "", hostRoots: [] };
}

/** Run `sh -c script` in the container; resolve stdout, reject on nonzero exit. */
function dockerSh(t: DockerTarget, script: string, input?: Buffer | string): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const args = ["exec", ...(input !== undefined ? ["-i"] : []), t.container, "sh", "-c", script];
    const child = spawn(t.bin, args, { stdio: [input !== undefined ? "pipe" : "ignore", "pipe", "pipe"] });
    const out: Buffer[] = [];
    const err: Buffer[] = [];
    child.stdout.on("data", (d) => out.push(d));
    child.stderr.on("data", (d) => err.push(d));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve(Buffer.concat(out));
      else reject(new Error(Buffer.concat(err).toString().trim() || `container command failed (${code})`));
    });
    if (input !== undefined && child.stdin) child.stdin.end(input);
  });
}

export function readOps(t: DockerTarget): ReadOperations {
  return {
    readFile: (p) => dockerSh(t, `cat -- ${quote(toContainer(t, p))}`),
    access: (p) => dockerSh(t, `test -r ${quote(toContainer(t, p))}`).then(() => {}),
    detectImageMimeType: async () => null,
  };
}

export function writeOps(t: DockerTarget): WriteOperations {
  return {
    // Content goes through stdin, so size and quoting never matter.
    writeFile: (p, content) => dockerSh(t, `cat > ${quote(toContainer(t, p))}`, content).then(() => {}),
    mkdir: (dir) => dockerSh(t, `mkdir -p -- ${quote(toContainer(t, dir))}`).then(() => {}),
  };
}

export function editOps(t: DockerTarget): EditOperations {
  const r = readOps(t);
  return {
    readFile: r.readFile,
    writeFile: writeOps(t).writeFile,
    access: (p) => {
      const c = quote(toContainer(t, p));
      return dockerSh(t, `test -r ${c} && test -w ${c}`).then(() => {});
    },
  };
}

/**
 * Build the in-container script for one bash call. The command runs as the
 * leader of its own session (setsid), and its process-group id is written to a
 * pid file so a timeout or abort can kill the whole group inside the container,
 * not just the host-side docker client.
 */
export function bashScript(t: DockerTarget, command: string, cwd: string, pidFile: string): string {
  // Setup lines exit on failure; the agent's command runs as its own block, so
  // a `;` inside it cannot run anything after a failed setup step.
  const lines = [`echo $$ > ${quote(pidFile)}`];
  if (t.prelude) lines.push(`${t.prelude} || exit 97`);
  lines.push(`cd ${quote(toContainer(t, cwd))} || exit 98`, command);
  return `exec setsid bash -c ${quote(lines.join("\n"))}`;
}

/** Kill the command's whole process group inside the container (POSIX sh syntax). */
export function killScript(pidFile: string): string {
  const f = quote(pidFile);
  return `pg=$(cat ${f} 2>/dev/null) && [ -n "$pg" ] && kill -9 -"$pg" 2>/dev/null; rm -f ${f}`;
}

export function bashOps(t: DockerTarget): BashOperations {
  return {
    exec: (command, cwd, { onData, signal, timeout }) =>
      new Promise((resolve, reject) => {
        const pidFile = `/tmp/pi-exec-${randomUUID()}.pgid`;
        const child = spawn(t.bin, ["exec", t.container, "sh", "-c", bashScript(t, command, cwd, pidFile)], {
          stdio: ["ignore", "pipe", "pipe"],
        });
        let timedOut = false;
        let killing = false;
        const killGroup = () => {
          if (killing) return;
          killing = true;
          // Kill inside the container first (the script also removes the pid
          // file), and only then the host-side docker client.
          void dockerSh(t, killScript(pidFile)).catch(() => {}).finally(() => child.kill("SIGKILL"));
        };
        const timer = timeout ? setTimeout(() => { timedOut = true; killGroup(); }, timeout * 1000) : undefined;
        child.stdout.on("data", onData);
        child.stderr.on("data", onData);
        const onAbort = () => killGroup();
        signal?.addEventListener("abort", onAbort, { once: true });
        child.on("error", (e) => {
          if (timer) clearTimeout(timer);
          signal?.removeEventListener("abort", onAbort);
          reject(e);
        });
        child.on("close", (code) => {
          if (timer) clearTimeout(timer);
          signal?.removeEventListener("abort", onAbort);
          if (!killing) void dockerSh(t, `rm -f ${quote(pidFile)}`).catch(() => {});
          if (signal?.aborted) reject(new Error("aborted"));
          else if (timedOut) reject(new Error(`timeout:${timeout}`));
          else resolve({ exitCode: code });
        });
      }),
  };
}

/** Fail closed unless the container exists and is running. */
export function assertRunning(t: DockerTarget): void {
  let state = "";
  try {
    state = execFileSync(t.bin, ["inspect", "-f", "{{.State.Running}}", t.container], { encoding: "utf8" }).trim();
  } catch {
    throw new Error("PI_DOCKER_CONTAINER is not a running container; refusing to run tools on the host");
  }
  if (state !== "true") throw new Error("PI_DOCKER_CONTAINER is not running; refusing to run tools on the host");
}

export default function dockerTools(pi: ExtensionAPI) {
  const hostCwd = process.cwd();
  const t = { ...targetFromEnv(process.env), hostRoots: [...new Set([hostCwd, realpathSync(hostCwd)])] };
  assertRunning(t);
  // Pi may resolve paths against its host cwd; every operation maps them back.
  pi.registerTool(createReadTool(t.workdir, { operations: readOps(t) }));
  pi.registerTool(createWriteTool(t.workdir, { operations: writeOps(t) }));
  pi.registerTool(createEditTool(t.workdir, { operations: editOps(t) }));
  pi.registerTool(createBashTool(t.workdir, { operations: bashOps(t) }));

  pi.on("user_bash", () => ({ operations: bashOps(t) }));
  pi.on("before_agent_start", async (event) => ({
    systemPrompt: event.systemPrompt.split(hostCwd).join(t.workdir),
  }));
}
