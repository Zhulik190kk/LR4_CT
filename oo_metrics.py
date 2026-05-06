"""
=============================================================
Лабораторна робота №4: Об'єктно-орієнтовані метрики коду
=============================================================
Утиліта аналізує Python-бібліотеки та обчислює:
  - DIT  — глибина дерева наслідування (Depth of Inheritance Tree)
  - NOC  — кількість безпосередніх нащадків (Number of Children)
  - MOOD-метрики: MHF, AHF, MIF, AIF, POF, COF
=============================================================
"""

import ast
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


# ─────────────────────────────────────────────
# Структура даних одного класу
# ─────────────────────────────────────────────
@dataclass
class ClassInfo:
    name: str
    full_name: str          # module.ClassName
    module: str

    bases: List[str] = field(default_factory=list)    # імена батьківських класів (рядки)

    # Методи: власні (визначені у цьому класі)
    own_methods: Set[str] = field(default_factory=set)
    # Атрибути: власні (присвоєння self.xxx у __init__ та інших методах)
    own_attrs: Set[str] = field(default_factory=set)

    # Видимість: public = не починається з "_"
    public_methods: Set[str] = field(default_factory=set)
    hidden_methods: Set[str] = field(default_factory=set)
    public_attrs: Set[str] = field(default_factory=set)
    hidden_attrs: Set[str] = field(default_factory=set)

    # Зчеплення: набір full_name класів, до яких звертається цей клас
    coupled_classes: Set[str] = field(default_factory=set)

    # Обчислені після побудови ієрархії
    dit: int = 0
    noc: int = 0

    # Успадковані та не перевизначені методи / атрибути
    inherited_methods: Set[str] = field(default_factory=set)
    overridden_methods: Set[str] = field(default_factory=set)
    inherited_attrs: Set[str] = field(default_factory=set)
    # Всі доступні методи / атрибути (власні + успадковані)
    all_methods: Set[str] = field(default_factory=set)
    all_attrs: Set[str] = field(default_factory=set)


# ─────────────────────────────────────────────
# Крок 1: Парсинг Python-файлів
# ─────────────────────────────────────────────

def collect_py_files(root_dirs: List[str]) -> List[str]:
    """Рекурсивно збирає всі .py файли з заданих директорій."""
    files = []
    for d in root_dirs:
        for dirpath, _, filenames in os.walk(d):
            for fn in filenames:
                if fn.endswith(".py"):
                    files.append(os.path.join(dirpath, fn))
    return files


def module_name_from_path(path: str, root: str) -> str:
    rel = os.path.relpath(path, os.path.dirname(root))
    return rel.replace(os.sep, ".").removesuffix(".py")


def is_hidden(name: str) -> bool:
    """True якщо ім'я є прихованим (починається з '_')."""
    return name.startswith("_") and name != "__init__"


def extract_classes_from_file(filepath: str, module: str) -> List[ClassInfo]:
    """Витягує інформацію про класи з одного файлу через ast."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            source = f.read()
        tree = ast.parse(source, filename=filepath)
    except SyntaxError:
        return []

    classes = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue

        ci = ClassInfo(
            name=node.name,
            full_name=f"{module}.{node.name}",
            module=module,
        )

        # Базові класи (просто рядки-імена)
        for base in node.bases:
            if isinstance(base, ast.Name):
                ci.bases.append(base.id)
            elif isinstance(base, ast.Attribute):
                ci.bases.append(base.attr)

        # Методи та атрибути
        for item in ast.walk(node):
            if isinstance(item, ast.FunctionDef) and item.col_offset > node.col_offset:
                # Тільки прямі методи (не вкладені класи)
                if item.col_offset == node.col_offset + 4 or _is_direct_method(item, node):
                    ci.own_methods.add(item.name)
                    if is_hidden(item.name):
                        ci.hidden_methods.add(item.name)
                    else:
                        ci.public_methods.add(item.name)
                    # Атрибути self.xxx
                    for stmt in ast.walk(item):
                        if isinstance(stmt, ast.Assign):
                            for t in stmt.targets:
                                if (isinstance(t, ast.Attribute) and
                                        isinstance(t.value, ast.Name) and
                                        t.value.id == "self"):
                                    ci.own_attrs.add(t.attr)
                        elif isinstance(stmt, ast.AnnAssign):
                            if (isinstance(stmt.target, ast.Attribute) and
                                    isinstance(stmt.target.value, ast.Name) and
                                    stmt.target.value.id == "self"):
                                ci.own_attrs.add(stmt.target.attr)

        for attr in ci.own_attrs:
            if is_hidden(attr):
                ci.hidden_attrs.add(attr)
            else:
                ci.public_attrs.add(attr)

        classes.append(ci)
    return classes


def _is_direct_method(func_node: ast.FunctionDef, class_node: ast.ClassDef) -> bool:
    """Перевіряє, чи є метод прямим (не вкладеним у вкладений клас)."""
    for item in class_node.body:
        if item is func_node:
            return True
    return False


# ─────────────────────────────────────────────
# Крок 2: Побудова ієрархії
# ─────────────────────────────────────────────

def build_hierarchy(all_classes: Dict[str, ClassInfo]):
    """
    Встановлює DIT та NOC для кожного класу.
    all_classes: {full_name -> ClassInfo}
    """
    # Будуємо індекс: коротке ім'я -> список full_name
    short_index: Dict[str, List[str]] = defaultdict(list)
    for fn, ci in all_classes.items():
        short_index[ci.name].append(fn)

    def resolve(short_name: str, current_module: str) -> Optional[str]:
        """Намагається знайти full_name для базового класу."""
        # 1. Шукаємо у тому ж модулі
        candidate = f"{current_module}.{short_name}"
        if candidate in all_classes:
            return candidate
        # 2. Шукаємо у батьківському модулі
        parts = current_module.split(".")
        for i in range(len(parts) - 1, 0, -1):
            candidate = ".".join(parts[:i]) + f".{short_name}"
            if candidate in all_classes:
                return candidate
        # 3. Просто перша знайдена
        if short_index[short_name]:
            return short_index[short_name][0]
        return None

    # Обчислення DIT рекурсивно з memo
    dit_cache: Dict[str, int] = {}

    def compute_dit(full_name: str, visited: Set[str] = None) -> int:
        if visited is None:
            visited = set()
        if full_name in dit_cache:
            return dit_cache[full_name]
        if full_name in visited:
            return 0  # уникаємо циклів
        visited.add(full_name)
        ci = all_classes.get(full_name)
        if not ci or not ci.bases:
            dit_cache[full_name] = 0
            return 0
        max_depth = 0
        for base_short in ci.bases:
            base_full = resolve(base_short, ci.module)
            if base_full and base_full != full_name:
                d = compute_dit(base_full, visited.copy()) + 1
                max_depth = max(max_depth, d)
        dit_cache[full_name] = max_depth
        return max_depth

    for fn in all_classes:
        all_classes[fn].dit = compute_dit(fn)

    # NOC: кількість прямих нащадків
    for fn, ci in all_classes.items():
        for base_short in ci.bases:
            base_full = resolve(base_short, ci.module)
            if base_full and base_full in all_classes:
                all_classes[base_full].noc += 1

    # Успадкування методів та атрибутів
    # (тільки один рівень вгору для простоти — відповідно до підходу "прямі батьки")
    for fn, ci in all_classes.items():
        ci.all_methods = set(ci.own_methods)
        ci.all_attrs = set(ci.own_attrs)
        for base_short in ci.bases:
            base_full = resolve(base_short, ci.module)
            if base_full and base_full in all_classes and base_full != fn:
                parent = all_classes[base_full]
                for m in parent.own_methods:
                    if m in ci.own_methods:
                        ci.overridden_methods.add(m)   # перевизначено
                    else:
                        ci.inherited_methods.add(m)    # успадковано і не перевизначено
                        ci.all_methods.add(m)
                for a in parent.own_attrs:
                    if a not in ci.own_attrs:
                        ci.inherited_attrs.add(a)
                        ci.all_attrs.add(a)


# ─────────────────────────────────────────────
# Крок 3: Метрики MOOD
# ─────────────────────────────────────────────

def compute_mood(all_classes: Dict[str, ClassInfo]) -> Dict[str, float]:
    """Обчислює 6 MOOD-метрик."""
    TC = len(all_classes)
    if TC == 0:
        return {}

    # MHF = sum(hidden_methods) / sum(all_methods)
    total_hidden_m = sum(len(c.hidden_methods) for c in all_classes.values())
    total_all_m = sum(len(c.own_methods) for c in all_classes.values())
    MHF = total_hidden_m / total_all_m if total_all_m else 0.0

    # AHF = sum(hidden_attrs) / sum(own_attrs)
    total_hidden_a = sum(len(c.hidden_attrs) for c in all_classes.values())
    total_all_a = sum(len(c.own_attrs) for c in all_classes.values())
    AHF = total_hidden_a / total_all_a if total_all_a else 0.0

    # MIF = sum(inherited_methods not overridden) / sum(all_methods available)
    total_inherited_m = sum(len(c.inherited_methods) for c in all_classes.values())
    total_avail_m = sum(len(c.all_methods) for c in all_classes.values())
    MIF = total_inherited_m / total_avail_m if total_avail_m else 0.0

    # AIF = sum(inherited_attrs) / sum(all_attrs)
    total_inherited_a = sum(len(c.inherited_attrs) for c in all_classes.values())
    total_avail_a = sum(len(c.all_attrs) for c in all_classes.values())
    AIF = total_inherited_a / total_avail_a if total_avail_a else 0.0

    # POF = sum(overridden_methods) / sum(new_methods * DC)
    # new_methods = власні методи; DC = кількість нащадків
    numerator_pof = sum(len(c.overridden_methods) for c in all_classes.values())
    denominator_pof = sum(len(c.own_methods) * c.noc for c in all_classes.values())
    POF = numerator_pof / denominator_pof if denominator_pof else 0.0

    # COF = sum_i(sum_j(is_client(Ci, Cj))) / (TC^2 - TC)
    # is_client(Cc, Cs) = 1 якщо Cc звертається до Cs і вони різні
    # (Тут ми апроксимуємо зчеплення через кількість класів, що мають нащадків,
    #  оскільки повний міжкласовий аналіз потребує складнішого трекінгу викликів)
    # Для коректності: рахуємо пари де NOC > 0 (клас-батько є постачальником)
    coupling_pairs = 0
    class_names = set(all_classes.keys())
    for ci in all_classes.values():
        for base_short in ci.bases:
            # Перевіряємо чи базовий клас є у нашому наборі
            for fn2, c2 in all_classes.items():
                if c2.name == base_short and fn2 != ci.full_name:
                    coupling_pairs += 1
                    break
    denom_cof = TC * TC - TC
    COF = coupling_pairs / denom_cof if denom_cof else 0.0

    return {
        "MHF": MHF,
        "AHF": AHF,
        "MIF": MIF,
        "AIF": AIF,
        "POF": POF,
        "COF": COF,
    }


# ─────────────────────────────────────────────
# Крок 4: Виведення результатів
# ─────────────────────────────────────────────

def print_report(all_classes: Dict[str, ClassInfo], mood: Dict[str, float]):
    sep = "=" * 72

    print(sep)
    print("  ЛАБОРАТОРНА РОБОТА №4: ОБ'ЄКТНО-ОРІЄНТОВАНІ МЕТРИКИ КОДУ")
    print(sep)
    print(f"  Всього класів проаналізовано: {len(all_classes)}")
    print()

    # ── DIT та NOC для кожного класу ──
    print(sep)
    print("  МЕТРИКА DIT (Depth of Inheritance Tree) та NOC (Number of Children)")
    print(sep)
    print(f"  {'Клас':<55} {'DIT':>5} {'NOC':>5}")
    print("-" * 72)

    sorted_classes = sorted(all_classes.values(), key=lambda c: (-c.dit, c.full_name))
    for ci in sorted_classes:
        short = ci.full_name
        if len(short) > 54:
            short = "..." + short[-51:]
        print(f"  {short:<55} {ci.dit:>5} {ci.noc:>5}")

    # ── Статистика DIT ──
    dit_vals = [c.dit for c in all_classes.values()]
    noc_vals = [c.noc for c in all_classes.values()]
    print("-" * 72)
    print(f"  Середній DIT: {sum(dit_vals)/len(dit_vals):.2f}  |  Макс DIT: {max(dit_vals)}")
    print(f"  Середній NOC: {sum(noc_vals)/len(noc_vals):.2f}  |  Макс NOC: {max(noc_vals)}")
    print()

    # ── Топ-10 найглибших ієрархій ──
    print(sep)
    print("  ТОП-10 КЛАСІВ З НАЙБІЛЬШОЮ ГЛИБИНОЮ НАСЛІДУВАННЯ (DIT)")
    print(sep)
    top_dit = sorted(all_classes.values(), key=lambda c: -c.dit)[:10]
    for i, ci in enumerate(top_dit, 1):
        print(f"  {i:2}. {ci.full_name:<55} DIT={ci.dit}  NOC={ci.noc}")
    print()

    # ── Топ-10 найширших класів ──
    print(sep)
    print("  ТОП-10 КЛАСІВ З НАЙБІЛЬШОЮ КІЛЬКІСТЮ НАЩАДКІВ (NOC)")
    print(sep)
    top_noc = sorted(all_classes.values(), key=lambda c: -c.noc)[:10]
    for i, ci in enumerate(top_noc, 1):
        print(f"  {i:2}. {ci.full_name:<55} NOC={ci.noc}  DIT={ci.dit}")
    print()

    # ── Методи та атрибути ──
    print(sep)
    print("  ЗВЕДЕНА ТАБЛИЦЯ МЕТОДІВ ТА АТРИБУТІВ (вибірка: класи з методами ≥ 5)")
    print(sep)
    print(f"  {'Клас':<45} {'Власн.м':>8} {'Прих.м':>8} {'Власн.а':>8} {'Прих.а':>8} {'Насл.м':>8}")
    print("-" * 72)
    filtered = [c for c in all_classes.values() if len(c.own_methods) >= 5]
    filtered = sorted(filtered, key=lambda c: -len(c.own_methods))
    for ci in filtered[:30]:
        short = ci.full_name
        if len(short) > 44:
            short = "..." + short[-41:]
        print(f"  {short:<45} {len(ci.own_methods):>8} {len(ci.hidden_methods):>8} "
              f"{len(ci.own_attrs):>8} {len(ci.hidden_attrs):>8} {len(ci.inherited_methods):>8}")
    print()

    # ── MOOD-метрики ──
    print(sep)
    print("  MOOD-МЕТРИКИ (Metrics for Object Oriented Design)")
    print(sep)

    metrics_info = {
        "MHF": ("Method Hiding Factor",    "Фактор закритості методів",
                "Частка прихованих методів від загальної кількості методів. "
                "Вище значення → краща інкапсуляція. Норма: 0.3–0.7."),
        "AHF": ("Attribute Hiding Factor", "Фактор закритості атрибутів",
                "Частка прихованих атрибутів. Ідеал ≈ 1.0 (всі атрибути приховані). "
                "Норма: ≥ 0.7."),
        "MIF": ("Method Inheritance Factor", "Фактор наслідування методів",
                "Частка успадкованих (не перевизначених) методів. "
                "Норма: 0.4–0.7. Якщо ≈ 0 — наслідування не використовується."),
        "AIF": ("Attribute Inheritance Factor", "Фактор наслідування атрибутів",
                "Частка успадкованих атрибутів. Аналогічно MIF."),
        "POF": ("Polymorphism Object Factor", "Фактор поліморфізму",
                "Частка перевизначених методів серед можливих. "
                "Норма: > 0 — є поліморфізм. При POF > 0.1 → зворотний ефект."),
        "COF": ("Coupling Factor", "Фактор зчеплення",
                "Частка пар класів з відношенням клієнт-постачальник. "
                "Чим менше — тим краще (менше залежностей)."),
    }

    for key, (eng, ukr, desc) in metrics_info.items():
        val = mood.get(key, 0.0)
        bar_len = int(val * 40)
        bar = "█" * bar_len + "░" * (40 - bar_len)
        print(f"\n  {key} — {ukr}")
        print(f"  ({eng})")
        print(f"  Значення: {val:.4f}  ({val*100:.1f}%)")
        print(f"  [{bar}]")
        print(f"  Пояснення: {desc}")

    print()
    print(sep)
    print("  ВИСНОВКИ ПО MOOD-МЕТРИКАХ")
    print(sep)
    mhf = mood.get("MHF", 0)
    ahf = mood.get("AHF", 0)
    mif = mood.get("MIF", 0)
    pof = mood.get("POF", 0)
    cof = mood.get("COF", 0)

    if mhf < 0.3:
        print(f"  ⚠ MHF={mhf:.3f} — низька інкапсуляція методів. Багато public-методів.")
    elif mhf > 0.7:
        print(f"  ✓ MHF={mhf:.3f} — висока інкапсуляція методів.")
    else:
        print(f"  ~ MHF={mhf:.3f} — помірна інкапсуляція методів.")

    if ahf > 0.7:
        print(f"  ✓ AHF={ahf:.3f} — атрибути добре приховані.")
    else:
        print(f"  ⚠ AHF={ahf:.3f} — значна частина атрибутів є публічними.")

    if mif < 0.1:
        print(f"  ⚠ MIF={mif:.3f} — наслідування методів майже не використовується.")
    else:
        print(f"  ~ MIF={mif:.3f} — помірне використання наслідування методів.")

    if pof < 0.01:
        print(f"  ⚠ POF={pof:.3f} — поліморфізм майже відсутній.")
    elif pof > 0.1:
        print(f"  ⚠ POF={pof:.3f} — надмірний поліморфізм (> 10%).")
    else:
        print(f"  ✓ POF={pof:.3f} — помірне використання поліморфізму.")

    if cof < 0.05:
        print(f"  ✓ COF={cof:.3f} — низьке зчеплення між класами (добре).")
    else:
        print(f"  ⚠ COF={cof:.3f} — відносно високе зчеплення між класами.")

    print()
    print(sep)
    print("  Аналіз завершено.")
    print(sep)


# ─────────────────────────────────────────────
# Головна функція
# ─────────────────────────────────────────────

def find_stdlib_root() -> str:
    """Автоматично знаходить корінь стандартної бібліотеки Python."""
    import sysconfig
    # Спроба 1: sysconfig (найнадійніший спосіб)
    stdlib = sysconfig.get_paths()["stdlib"]
    if os.path.isdir(stdlib):
        return stdlib
    # Спроба 2: через модуль os
    return os.path.dirname(os.__file__)


def main():
    stdlib_root = find_stdlib_root()
    print(f"Коренева директорія stdlib: {stdlib_root}")

    # Модулі для аналізу — існують на будь-якій платформі (Linux / macOS / Windows)
    module_names = [
        "unittest", "email", "http", "urllib",
        "json", "logging", "xml", "asyncio",
    ]

    target_dirs = []
    for name in module_names:
        candidate = os.path.join(stdlib_root, name)
        if os.path.isdir(candidate):
            target_dirs.append(candidate)
        else:
            print(f"  [пропущено] {candidate} — не знайдено")

    if not target_dirs:
        print("ПОМИЛКА: не знайдено жодної директорії стандартної бібліотеки.")
        print(f"Перевірте вміст: {stdlib_root}")
        sys.exit(1)

    print("Збір .py файлів...")
    py_files = collect_py_files(target_dirs)
    total_lines = sum(
        sum(1 for _ in open(f, encoding="utf-8", errors="ignore"))
        for f in py_files
    )
    print(f"Знайдено файлів: {len(py_files)}")
    print(f"Загальна кількість рядків: {total_lines:,} ({total_lines/1000:.1f} KLOC)")

    print("Парсинг класів...")
    all_classes: Dict[str, ClassInfo] = {}
    for fp in py_files:
        rel = os.path.relpath(fp, stdlib_root).replace(os.sep, ".").removesuffix(".py")
        classes = extract_classes_from_file(fp, rel)
        for ci in classes:
            all_classes[ci.full_name] = ci

    print(f"Знайдено класів: {len(all_classes)}")

    print("Побудова ієрархії наслідування...")
    build_hierarchy(all_classes)

    print("Обчислення MOOD-метрик...")
    mood = compute_mood(all_classes)

    print()
    print_report(all_classes, mood)


if __name__ == "__main__":
    main()
