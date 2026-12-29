"""Minimalist Google-style desktop GUI for the VSM search engine."""

import os
import re
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from index_constructor import build_index, load_index, save_index
from retrieval import search


CORPUS_DIR = os.path.abspath("corpus")
INDEX_PATH = os.path.abspath("index.json")

PLACEHOLDER = "Search documents..."
BG = "#ffffff"
TEXT = "#202124"
MUTED = "#5f6368"
LINK = "#1a0dab"
BORDER = "#dfe1e5"
BTN_BG = "#f8f9fa"
BTN_HOVER = "#f1f3f4"


class GoogleStyleSearchGUI:
    """Minimalist search interface inspired by Google Search."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Search")
        self.root.geometry("820x620")
        self.root.minsize(600, 440)
        self.root.configure(bg=BG)

        self.index: dict | None = None
        self.doc_count = 0
        self.is_building = False
        self.last_results: list[tuple[str, float]] = []
        self.last_query = ""

        self.viewing_doc = False

        self._build_ui()
        self._load_or_build_index()

    def _build_ui(self) -> None:
        self.container = tk.Frame(self.root, bg=BG)
        self.container.pack(fill=tk.BOTH, expand=True, padx=32, pady=24)

        # Header + Search bar
        self.header_frame = tk.Frame(self.container, bg=BG)
        self.header_frame.pack(fill=tk.X, pady=(40, 20))

        self.title_label = tk.Label(
            self.header_frame,
            text="IR Search",
            font=("Segoe UI", 28, "bold"),
            fg=TEXT,
            bg=BG,
        )
        self.title_label.pack(pady=(0, 16))

        search_row = tk.Frame(self.header_frame, bg=BG)
        search_row.pack()

        entry_border = tk.Frame(
            search_row, bg=BORDER, padx=1, pady=1
        )
        entry_border.pack(side=tk.LEFT)

        self.query_var = tk.StringVar()
        self.query_entry = tk.Entry(
            entry_border,
            textvariable=self.query_var,
            font=("Segoe UI", 12),
            width=44,
            bd=0,
            bg=BG,
            fg=MUTED,
            insertbackground=TEXT,
        )
        self.query_entry.insert(0, PLACEHOLDER)
        self.query_entry.pack(side=tk.LEFT, ipady=7, padx=(12, 4))
        self.query_entry.bind("<FocusIn>", self._on_entry_focus_in)
        self.query_entry.bind("<FocusOut>", self._on_entry_focus_out)
        self.query_entry.bind("<Return>", lambda _e: self._run_search())
        self.query_entry.bind("<KeyRelease>", self._on_key_release)

        self.clear_btn = tk.Label(
            entry_border,
            text="✕",
            font=("Segoe UI", 10),
            fg=MUTED,
            bg=BG,
            cursor="hand2",
            padx=8,
        )
        self.clear_btn.bind("<Button-1>", lambda _e: self._clear_search())

        self.search_btn = tk.Button(
            search_row,
            text="Search",
            command=self._run_search,
            font=("Segoe UI", 10),
            bg=BTN_BG,
            fg=TEXT,
            activebackground=BTN_HOVER,
            relief=tk.FLAT,
            padx=16,
            pady=8,
            cursor="hand2",
        )
        self.search_btn.pack(side=tk.LEFT, padx=(10, 0))
        self.search_btn.bind("<Enter>", lambda _e: self.search_btn.config(bg=BTN_HOVER))
        self.search_btn.bind("<Leave>", lambda _e: self.search_btn.config(bg=BTN_BG))

        # Subtle status + rebuild link
        status_row = tk.Frame(self.header_frame, bg=BG)
        status_row.pack(pady=(8, 0))

        self.info_label = tk.Label(
            status_row,
            text="",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
        )
        self.info_label.pack(side=tk.LEFT)

        self.rebuild_link = tk.Label(
            status_row,
            text=" · Rebuild index",
            font=("Segoe UI", 9, "underline"),
            fg=MUTED,
            bg=BG,
            cursor="hand2",
        )
        self.rebuild_link.pack(side=tk.LEFT)
        self.rebuild_link.bind("<Button-1>", lambda _e: self._start_build_index())

        self.root.bind("<Escape>", self._on_escape)

        # Results / Document view area
        self.content_frame = tk.Frame(self.container, bg=BG)
        self.content_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(self.content_frame, bg=BG, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(
            self.content_frame, orient=tk.VERTICAL, command=self.canvas.yview
        )
        self.results_frame = tk.Frame(self.canvas, bg=BG)

        self.results_frame.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas_window = self.canvas.create_window(
            (0, 0), window=self.results_frame, anchor="nw"
        )
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfig(self.canvas_window, width=e.width),
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.bind_all(
            "<MouseWheel>",
            lambda e: self.canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"),
        )

    def _load_or_build_index(self) -> None:
        if os.path.isfile(INDEX_PATH):
            try:
                self.index = load_index(INDEX_PATH)
                self.doc_count = len(
                    {doc_id for postings in self.index.values() for doc_id in postings}
                )
                self.info_label.config(text=f"{self.doc_count} documents indexed")
                return
            except Exception:
                pass

        if os.path.isdir(CORPUS_DIR):
            self._start_build_index()
        else:
            self.info_label.config(text="Corpus folder not found")

    def _start_build_index(self) -> None:
        if self.is_building:
            return
        self.is_building = True
        self.info_label.config(text="Building index...")
        threading.Thread(target=self._build_worker, daemon=True).start()

    def _build_worker(self) -> None:
        try:
            index = build_index(CORPUS_DIR)
            save_index(index, INDEX_PATH)
            doc_count = len(
                [f for f in os.listdir(CORPUS_DIR) if f.lower().endswith(".txt")]
            )
            self.root.after(0, self._on_build_done, index, doc_count)
        except Exception as exc:
            self.root.after(0, self._on_build_error, str(exc))

    def _on_build_done(self, index: dict, doc_count: int) -> None:
        self.index = index
        self.doc_count = doc_count
        self.is_building = False
        self.info_label.config(text=f"{self.doc_count} documents indexed")

    def _on_build_error(self, msg: str) -> None:
        self.is_building = False
        self.info_label.config(text="Index build failed")
        messagebox.showerror("Error", msg)

    def _on_entry_focus_in(self, _event: tk.Event) -> None:
        if self.query_entry.get() == PLACEHOLDER:
            self.query_entry.delete(0, tk.END)
            self.query_entry.config(fg=TEXT)

    def _on_entry_focus_out(self, _event: tk.Event) -> None:
        if not self.query_entry.get().strip():
            self.query_entry.delete(0, tk.END)
            self.query_entry.insert(0, PLACEHOLDER)
            self.query_entry.config(fg=MUTED)
            self.clear_btn.pack_forget()

    def _on_key_release(self, _event: tk.Event) -> None:
        val = self.query_entry.get()
        if val and val != PLACEHOLDER:
            self.clear_btn.pack(side=tk.RIGHT)
        else:
            self.clear_btn.pack_forget()

    def _clear_search(self) -> None:
        self.query_entry.delete(0, tk.END)
        self.query_entry.config(fg=TEXT)
        self.clear_btn.pack_forget()
        self.query_entry.focus_set()

    def _on_escape(self, _event: tk.Event) -> None:
        if self.viewing_doc:
            self._show_results()
        else:
            self._clear_search()

    def _run_search(self) -> None:
        if self.index is None:
            self.info_label.config(text="Index is still building, please wait...")
            return

        query = self.query_var.get().strip()
        if not query or query == PLACEHOLDER:
            return

        self.last_query = query
        self.last_results = search(query, self.index, self.doc_count)

        # Compact header once a search is performed
        self.header_frame.pack_configure(pady=(0, 14))
        self.title_label.config(font=("Segoe UI", 18, "bold"))
        self.title_label.pack_configure(pady=(0, 8))

        self._show_results()

    def _clear_content(self) -> None:
        for widget in self.results_frame.winfo_children():
            widget.destroy()
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def _show_results(self) -> None:
        self.viewing_doc = False
        self._clear_content()
        self.canvas.yview_moveto(0)

        if not self.last_results:
            tk.Label(
                self.results_frame,
                text=f"No results found for '{self.last_query}'.",
                font=("Segoe UI", 11),
                fg=MUTED,
                bg=BG,
            ).pack(anchor="w", pady=12)
            return

        tk.Label(
            self.results_frame,
            text=f"{len(self.last_results)} results",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
        ).pack(anchor="w", pady=(0, 12))

        for doc_id, score in self.last_results:
            item = tk.Frame(self.results_frame, bg=BG)
            item.pack(fill=tk.X, pady=(0, 16))

            title = tk.Label(
                item,
                text=doc_id,
                font=("Segoe UI", 12, "underline"),
                fg=LINK,
                bg=BG,
                cursor="hand2",
            )
            title.pack(anchor="w")
            title.bind("<Button-1>", lambda _e, d=doc_id: self._open_document(d))

            snippet = self._get_snippet(doc_id)
            tk.Label(
                item,
                text=snippet,
                font=("Segoe UI", 10),
                fg=TEXT,
                bg=BG,
                wraplength=720,
                justify=tk.LEFT,
            ).pack(anchor="w", pady=(2, 0))

            tk.Label(
                item,
                text=f"Score: {score:.4f}",
                font=("Segoe UI", 8),
                fg=MUTED,
                bg=BG,
            ).pack(anchor="w", pady=(2, 0))

    def _get_snippet(self, doc_id: str, max_len: int = 180) -> str:
        path = os.path.join(CORPUS_DIR, doc_id)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = " ".join(f.read().split())
            return text[:max_len] + ("..." if len(text) > max_len else "")
        except Exception:
            return ""

    def _open_document(self, doc_id: str) -> None:
        self.viewing_doc = True
        self._clear_content()
        self.canvas.yview_moveto(0)

        back = tk.Label(
            self.results_frame,
            text="← Back to results",
            font=("Segoe UI", 10, "underline"),
            fg=LINK,
            bg=BG,
            cursor="hand2",
        )
        back.pack(anchor="w", pady=(0, 12))
        back.bind("<Button-1>", lambda _e: self._show_results())

        tk.Label(
            self.results_frame,
            text=doc_id,
            font=("Segoe UI", 14, "bold"),
            fg=TEXT,
            bg=BG,
        ).pack(anchor="w", pady=(0, 10))

        path = os.path.join(CORPUS_DIR, doc_id)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except Exception as exc:
            content = f"Could not read file: {exc}"

        text_box = tk.Text(
            self.results_frame,
            wrap=tk.WORD,
            font=("Segoe UI", 10),
            bg=BG,
            fg=TEXT,
            bd=0,
            highlightthickness=0,
            height=22,
        )
        text_box.insert("1.0", content)
        text_box.tag_configure("hl", background="#fff3a8")

        for term in set(re.findall(r"\w+", self.last_query)):
            if len(term) <= 1:
                continue
            start = "1.0"
            while True:
                pos = text_box.search(
                    rf"\m{re.escape(term)}\M",
                    start,
                    stopindex=tk.END,
                    nocase=True,
                    regexp=True,
                )
                if not pos:
                    break
                end = f"{pos}+{len(term)}c"
                text_box.tag_add("hl", pos, end)
                start = end

        text_box.config(state=tk.DISABLED)
        text_box.pack(fill=tk.BOTH, expand=True)


def main() -> None:
    root = tk.Tk()
    GoogleStyleSearchGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
