export default function ({ parentElement, data, setTriggerValue }) {
    const canvas = parentElement.querySelector("canvas");
    const clear = parentElement.querySelector(".clear");
    const predict = parentElement.querySelector(".predict");
    const pad = parentElement.querySelector(".pad");
    pad.dataset.tone = data.tone;
    pad.dataset.compact = data.compact;
    predict.textContent = data.label;

    if (canvas.width !== data.size || canvas.height !== data.size) {
        canvas.width = data.size;
        canvas.height = data.size;
        delete canvas.dataset.ink;
    }

    const context = canvas.getContext("2d");
    const brush = 26;
    context.lineWidth = brush;
    context.lineCap = "round";
    context.lineJoin = "round";
    context.strokeStyle = "#fff";
    context.fillStyle = "#fff";

    let activePointer = null;
    let lastPoint = null;

    function updateButtons() {
        const hasInk = canvas.dataset.ink === "true";
        clear.disabled = !hasInk;
        predict.disabled = !hasInk || !data.enabled;
    }

    function point(event) {
        const rect = canvas.getBoundingClientRect();
        return [
            (event.clientX - rect.left) * canvas.width / rect.width,
            (event.clientY - rect.top) * canvas.height / rect.height,
        ];
    }

    canvas.onpointerdown = (event) => {
        if (!event.isPrimary || event.button !== 0) return;
        event.preventDefault();
        activePointer = event.pointerId;
        canvas.setPointerCapture(activePointer);
        lastPoint = point(event);
        context.beginPath();
        context.arc(...lastPoint, brush / 2, 0, 2 * Math.PI);
        context.fill();
        canvas.dataset.ink = "true";
        updateButtons();
    };

    canvas.onpointermove = (event) => {
        if (event.pointerId !== activePointer) return;
        if (event.buttons === 0) {
            endStroke(event);
            return;
        }
        const next = point(event);
        context.beginPath();
        context.moveTo(...lastPoint);
        context.lineTo(...next);
        context.stroke();
        lastPoint = next;
    };

    function endStroke(event) {
        if (event.pointerId === activePointer) activePointer = null;
    }

    canvas.onpointerup = endStroke;
    canvas.onpointercancel = endStroke;
    canvas.onlostpointercapture = (event) => {
        if (event.buttons === 0) endStroke(event);
    };

    clear.onclick = () => {
        context.clearRect(0, 0, canvas.width, canvas.height);
        delete canvas.dataset.ink;
        updateButtons();
        setTriggerValue("action", { kind: "clear" });
    };

    predict.onclick = () => {
        setTriggerValue("action", { kind: "predict", png: canvas.toDataURL("image/png") });
    };

    updateButtons();
}
