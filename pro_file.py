"""
Settings files (.pro) for every script: one setting per line, the same settings as on the command line.

    # anything after # is a comment; blank lines are ignored
    rve       = "rve100"        # text with or without quotes
    points    = 32
    n_val     =                 # empty: the script's default
    k         = 4 8 16 32       # only where the setting itself is a list (clustering.py --k)

Names are the command-line option names with "_" for "-" (n_train for --n-train). A run is
    python train_network.py rve100_train40_val10_K32_key2.pro
    python train_network.py rve100_train40_val10_K32_key2.pro --key 3     (the command line wins)
The file can also be written INSIDE each script, in its SETTINGS_FILE line near the top; the script then runs
without any argument (python train_network.py, or an editor's Run button). A file named on the command line
replaces it, and SETTINGS_FILE = None turns it off.
The file can be given as a path (absolute, or relative to the current folder, the project folder or code/)
or by its name alone, with or without ".pro"; a name is looked for anywhere below <PROJECT_DIR>/inputs
(it must be unique there).
Unknown names, repeated names, wrong types and values outside the allowed choices stop the script with
the line number. The settings that were used can be written back with write_pro_file().
"""
import argparse
import glob
import os
import sys

from settings import CODE_DIR, PROJECT_DIR

INPUTS_DIR = os.path.join(PROJECT_DIR, "inputs")


class ProFileError(ValueError):
    pass


def find_pro_file(name):
    """
    Path of a .pro file given as an absolute path, a path relative to the current folder, the project folder
    or code/, or by its (unique) name anywhere under inputs/.
    """
    name = os.path.expanduser(name)
    candidates = [name] if name.endswith(".pro") else [name + ".pro", name]
    for candidate in candidates:
        for base in ("", PROJECT_DIR, CODE_DIR):
            path = os.path.join(base, candidate) if base else candidate
            if os.path.isfile(path):
                return os.path.abspath(path)
    base = os.path.basename(candidates[0])
    matches = sorted(set(glob.glob(os.path.join(INPUTS_DIR, "**", base), recursive=True)))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ProFileError(f"settings file '{name}' not found here or under {INPUTS_DIR}")
    raise ProFileError(f"'{name}' is not unique under {INPUTS_DIR}; give the path:\n  " + "\n  ".join(matches))


def read_pro_file(file_name):
    """{name: (text value or None for empty, line number)} of a .pro file."""
    settings = {}
    with open(file_name) as f:
        for number, line in enumerate(f, start=1):
            text = _strip_comment(line).strip()
            if not text:
                continue
            if "=" not in text:
                raise ProFileError(f"{file_name}, line {number}: expected 'name = value', got '{text}'")
            name, value = (part.strip() for part in text.split("=", 1))
            name = name.replace("-", "_")
            if not name.isidentifier():
                raise ProFileError(f"{file_name}, line {number}: '{name}' is not a valid setting name")
            if name in settings:
                raise ProFileError(f"{file_name}, line {number}: '{name}' is set twice "
                                   f"(first on line {settings[name][1]})")
            settings[name] = (_unquote(value) if value else None, number)
    return settings


def _strip_comment(line):
    quote = None
    for i, character in enumerate(line):
        if character in "\"'" and quote in (None, character):
            quote = None if quote else character
        elif character == "#" and quote is None:
            return line[:i]
    return line


def _unquote(value):
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _check_value(file_name, number, name, action, text):
    """Converts one value as argparse would; error messages point at the file line."""
    values = text.split() if action.nargs in ("+", "*") else [text]
    if action.nargs not in ("+", "*") and len(text.split()) > 1 and action.type in (int, float):
        raise ProFileError(f"{file_name}, line {number}: '{name}' takes one value, got '{text}'")
    for value in values:
        try:
            converted = action.type(value) if action.type else value
        except (TypeError, ValueError):
            raise ProFileError(f"{file_name}, line {number}: '{name}' must be "
                               f"{getattr(action.type, '__name__', 'valid')}, got '{value}'") from None
        if action.choices is not None and converted not in action.choices:
            raise ProFileError(f"{file_name}, line {number}: '{name}' must be one of "
                               f"{list(action.choices)}, got '{value}'")
    return values


def parse_arguments(parser, argv=None, settings_file=None):
    """
    parser.parse_args, but a first argument that does not start with "-" is a .pro file (path or name): its
    settings come first and the rest of the command line overrides them. Adds args.pro_file (absolute path, or None).
    settings_file: the .pro file written inside the script (SETTINGS_FILE); it is used when the command line
    names no .pro file, so the script can be started without any argument (e.g. with an editor's Run button).
    Options typed on the command line still override it.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if settings_file and (not argv or argv[0].startswith("-")) and not {"-h", "--help"} & set(argv):
        argv = [settings_file] + argv
    if not argv or argv[0].startswith("-"):
        args = parser.parse_args(argv)
        args.pro_file = None
        return args
    try:
        file_name = find_pro_file(argv[0])
        options = {action.dest: action for action in parser._actions if action.option_strings and action.dest != "help"}
        from_file = []
        for name, (text, number) in read_pro_file(file_name).items():
            if name not in options:
                raise ProFileError(f"{file_name}, line {number}: unknown setting '{name}'; this script knows: "
                                   + ", ".join(sorted(options)))
            if text is None:                                    # empty: keep the default
                continue
            action = options[name]
            if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
                if text.lower() not in ("true", "false", "yes", "no"):
                    raise ProFileError(f"{file_name}, line {number}: '{name}' must be true or false")
                if (text.lower() in ("true", "yes")) == isinstance(action, argparse._StoreTrueAction):
                    from_file.append(action.option_strings[0])
                continue
            from_file += [action.option_strings[0]] + _check_value(file_name, number, name, action, text)
        given = set(from_file + argv[1:])
        missing = [action.dest for action in options.values()
                   if action.required and not given & set(action.option_strings)]
        if missing:
            raise ProFileError(f"{file_name}: required setting(s) missing: " + ", ".join(missing))
    except ProFileError as error:
        parser.error(str(error))
    print(f"settings: {file_name}" + (f" (command line: {' '.join(argv[1:])})" if argv[1:] else ""), flush=True)
    args = parser.parse_args(from_file + argv[1:])
    args.pro_file = file_name
    return args


def write_pro_file(file_name, settings, header=None):
    """Writes {name: value} as a .pro file (lists as space-separated values, None as empty)."""
    lines = [f"# {line}" for line in (header or "").splitlines()]
    width = max(len(name) for name in settings)
    for name, value in settings.items():
        if value is None:
            text = ""
        elif isinstance(value, (list, tuple)):
            text = " ".join(str(v) for v in value)
        elif isinstance(value, str):
            text = f'"{value}"'
        else:
            text = repr(value) if isinstance(value, float) else str(value)
        lines.append(f"{name:<{width}} = {text}".rstrip())
    os.makedirs(os.path.dirname(os.path.abspath(file_name)), exist_ok=True)
    with open(file_name, "w") as f:
        f.write("\n".join(lines) + "\n")

