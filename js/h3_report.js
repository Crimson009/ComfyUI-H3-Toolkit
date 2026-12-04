import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

// Nodes that return a text report in their `ui.text` output: node id -> minimum node size [w, h]
const REPORT_NODES = {
    MiniMaxH3ResolutionBenchmark: [640, 520],
    MiniMaxH3HardwareInfo: [640, 520],
    MiniMaxH3AudioEnhanceLight: [460, 460],
    MiniMaxH3AudioEnhanceAI: [460, 460],
    MiniMaxH3VideoMosaic: [460, 300],
};

app.registerExtension({
    name: "H3Toolkit.Report",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const minSize = REPORT_NODES[nodeData.name];
        if (!minSize) return;
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const text = (message?.text || []).join("\n");
            if (!text) return;
            let widget = this.widgets?.find((w) => w.name === "h3_report");
            if (!widget) {
                widget = ComfyWidgets["STRING"](this, "h3_report", ["STRING", { multiline: true }], app).widget;
                widget.serialize = false;
                if (widget.inputEl) {
                    widget.inputEl.readOnly = true;
                    widget.inputEl.style.fontFamily = "monospace";
                    widget.inputEl.style.fontSize = "11px";
                }
            }
            widget.value = text;
            this.setSize([Math.max(this.size[0], minSize[0]), Math.max(this.size[1], minSize[1])]);
            app.graph.setDirtyCanvas(true, true);
        };
    },
});
