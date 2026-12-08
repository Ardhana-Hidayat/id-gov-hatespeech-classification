import pathlib
p = pathlib.Path(r"demo\app.py")
t = p.read_text(encoding="utf-8")
for _ in range(3):
    try:
        t2 = t.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        break
    if t2 == t:
        break
    t = t2
p.write_text(t, encoding="utf-8")
print("selesai")