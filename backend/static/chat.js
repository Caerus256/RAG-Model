// Chat page: upload PDFs, list them, ask questions and show the cited sources.
// Text from the server is always added with textContent, never innerHTML, so
// nothing in a document or an answer can run as HTML in the page.

const chatArea = document.getElementById("chatArea");
const userInput = document.getElementById("userInput");
const sendButton = document.getElementById("sendButton");
const uploadButton = document.getElementById("uploadButton");
const fileInput = document.getElementById("fileInput");
const documentList = document.getElementById("documentList");

function setBusy(button, spinnerId, busy) {
    button.disabled = busy;
    document.getElementById(spinnerId).style.display = busy ? "inline-block" : "none";
}

function appendMessage(sender, text, sources) {
    const message = document.createElement("div");
    message.classList.add("message");

    const bubble = document.createElement("div");
    bubble.classList.add(sender === "user" ? "user-message" : "bot-message");
    bubble.textContent = text;
    message.appendChild(bubble);

    if (sources && sources.length > 0) {
        const details = document.createElement("details");
        details.classList.add("sources");
        const summary = document.createElement("summary");
        summary.textContent = "Sources (" + sources.length + ")";
        details.appendChild(summary);
        for (const source of sources) {
            const label = document.createElement("div");
            label.textContent = "[" + source.number + "] " + source.filename + ", page " + source.page;
            const quote = document.createElement("blockquote");
            quote.textContent = source.text;
            details.appendChild(label);
            details.appendChild(quote);
        }
        message.appendChild(details);
    }

    chatArea.appendChild(message);
    chatArea.scrollTop = chatArea.scrollHeight;
}

// Every endpoint answers JSON; on failure it carries an "error" message.
async function callApi(url, options) {
    const response = await fetch(url, options);
    if (response.status === 401) {
        window.location.href = "/login";
        throw new Error("Please log in again.");
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(data.error || "Something went wrong.");
    }
    return data;
}

async function loadDocuments() {
    try {
        const data = await callApi("/documents");
        documentList.replaceChildren();
        if (data.documents.length === 0) {
            const empty = document.createElement("li");
            empty.textContent = "Nothing uploaded yet.";
            documentList.appendChild(empty);
        }
        for (const doc of data.documents) {
            const item = document.createElement("li");
            item.textContent = doc.filename;
            const info = document.createElement("small");
            info.textContent = doc.pages + " pages, " + doc.chunks + " chunks";
            item.appendChild(info);
            documentList.appendChild(item);
        }
    } catch (error) {
        console.error(error);
    }
}

async function sendMessage() {
    const question = userInput.value.trim();
    if (question === "") return;
    appendMessage("user", question);
    userInput.value = "";
    setBusy(sendButton, "sendLoading", true);
    try {
        const data = await callApi("/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question: question }),
        });
        appendMessage("bot", data.answer, data.sources);
    } catch (error) {
        appendMessage("bot", error.message);
    } finally {
        setBusy(sendButton, "sendLoading", false);
    }
}

async function uploadFile() {
    const file = fileInput.files[0];
    if (!file) {
        appendMessage("bot", "Choose a PDF file first.");
        return;
    }
    const formData = new FormData();
    formData.append("file", file);
    setBusy(uploadButton, "uploadLoading", true);
    try {
        const data = await callApi("/upload", { method: "POST", body: formData });
        appendMessage("bot", data.message);
        fileInput.value = "";
        await loadDocuments();
    } catch (error) {
        appendMessage("bot", error.message);
    } finally {
        setBusy(uploadButton, "uploadLoading", false);
    }
}

sendButton.addEventListener("click", sendMessage);
uploadButton.addEventListener("click", uploadFile);
userInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") sendMessage();
});

loadDocuments();
