import os
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

os.chdir(Path(__file__).resolve().parent)
try:
    from PIL import Image, ImageOps, ImageTk
    from predict import load_model, predict
    model, labels, threshold = load_model()
except (ImportError, OSError) as error:
    messagebox.showerror("Не удалось запустить программу", str(error))
    raise SystemExit(1)


def choose_photos():
    global photos, index
    selected = filedialog.askopenfilenames(
        title="Выберите фотографии",
        filetypes=[("Изображения", "*.jpg *.jpeg *.png *.webp")]
    )
    if selected:
        photos = selected
        index = 0
        saved_words.clear()
        show_photo()


def show_photo(step=0):
    global index
    if not photos:
        return
    index = (index + step) % len(photos)
    path = photos[index]
    filename.config(text=f"{index + 1} из {len(photos)}  ·  {Path(path).name}")
    try:
        with Image.open(path) as source:
            size = (preview.winfo_width(), preview.winfo_height())
            photo = ImageOps.contain(ImageOps.exif_transpose(source), size)
            preview.image = ImageTk.PhotoImage(photo)
        preview.config(image=preview.image, text="")
        if path not in saved_words:
            words = predict(path, model, labels, threshold)
            saved_words[path] = ", ".join(words)
        result.set(saved_words[path] or "Ключевые слова не найдены")
    except OSError:
        saved_words.pop(path, None)
        preview.config(image="", text="Не удалось открыть изображение")
        result.set("")


def copy_words():
    if photos and saved_words.get(photos[index]):
        window.clipboard_clear()
        window.clipboard_append(result.get())


photos = ()
index = 0
saved_words = {}

window = tk.Tk()
window.title("Подбор ключевых слов")
window.geometry("900x650")

bar = tk.Frame(window)
bar.pack(pady=8)
tk.Button(bar, text="Назад", command=lambda: show_photo(-1)).pack(side="left")
tk.Button(bar, text="Выбрать фото", command=choose_photos).pack(side="left", padx=8)
tk.Button(bar, text="Вперёд", command=lambda: show_photo(1)).pack(side="left")
filename = tk.Label(window)
filename.pack()

bottom = tk.Frame(window)
bottom.pack(side="bottom", fill="x", padx=12, pady=8)
tk.Label(bottom, text="Ключевые слова").pack(side="left")
tk.Button(bottom, text="Копировать", command=copy_words).pack(side="right")
result = tk.StringVar()
field = tk.Entry(bottom, textvariable=result, state="readonly")
field.pack(side="left", fill="x", expand=True, padx=8)

preview = tk.Label(window, text="Выберите одну или несколько фотографий")
preview.pack(fill="both", expand=True)
window.mainloop()
