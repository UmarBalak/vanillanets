const vscode = require("vscode");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");

const { randomBytes } = require("node:crypto");

async function openMonitor() {
    const directory = await fs.mkdtemp(path.join(os.tmpdir(), "vanillanets-"));
    const panel = vscode.window.createWebviewPanel(
        "vanillanets.monitor", "VanillaNets", vscode.ViewColumn.Beside,
        { enableScripts: true, localResourceRoots: [], retainContextWhenHidden: true }
    );
    const nonce = randomBytes(18).toString("base64");
    const css = await fs.readFile(path.join(__dirname, "panel.css"), "utf8");
    const script = await fs.readFile(path.join(__dirname, "panel.js"), "utf8");
    let ready = false;
    let lastFrame = "";
    panel.webview.onDidReceiveMessage(message => {
        if (message === "ready") {
            ready = true;
            lastFrame = "";
        }
    });
    panel.onDidChangeViewState(() => {
        if (panel.visible) lastFrame = "";
    });
    panel.webview.html = `<!doctype html><html><head>
        <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-${nonce}'">
        <style>${css}</style></head><body>
        <header><strong>VanillaNets</strong><span id="status">Waiting for training</span></header>
        <nav></nav><aside hidden></aside><main>Run a Python script with LiveMonitor() in the VanillaNets terminal.</main>
        <script nonce="${nonce}">${script}</script></body></html>`;
    const terminal = vscode.window.createTerminal({
        name: "VanillaNets",
        env: { VANILLANETS_PANEL: directory }
    });
    terminal.show();

    let closed = false;
    async function refresh() {
        try {
            if (!ready || !panel.visible) return;
            const frame = await fs.readFile(path.join(directory, "frame"), "utf8");
            if (!closed && frame !== lastFrame) {
                const delivered = await panel.webview.postMessage(JSON.parse(frame));
                if (delivered) lastFrame = frame;
            }
        } catch (error) {
            if (!["ENOENT", "EBUSY", "EPERM"].includes(error.code)) {
                console.error("VanillaNets monitor", error);
            }
        } finally {
            if (!closed) timer = setTimeout(refresh, panel.visible ? 100 : 300);
        }
    }
    let timer = setTimeout(refresh, 250);
    panel.onDidDispose(async () => {
        closed = true;
        clearTimeout(timer);
        await fs.rm(directory, { recursive: true, force: true });
    });
}

exports.activate = context => {
    context.subscriptions.push(vscode.commands.registerCommand("vanillanets.monitor", openMonitor));
};
