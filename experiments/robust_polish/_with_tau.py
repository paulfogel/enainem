"""Run one of the numbered scripts with another default threshold.

    python _with_tau.py 0.1 25_estimator_three_way.py /path/to/repo O 10
    python _with_tau.py 0.1:nndsvd 25_estimator_three_way.py /path/to/repo O 10

A second field after a colon forces the start of the second-stage fit
("nndsvd", "nndsvda" or "random"), whatever the script's `init`.

Changes the default of every ``target_polish_tau`` argument of the package
before the script runs, so the script itself is untouched. A measurement
tool, not a setting: the package's default is unchanged on disk.
"""
import inspect, runpy, sys

setting, script, rest = sys.argv[1].split(":"), sys.argv[2], sys.argv[3:]
tau = float(setting[0])
sys.path.insert(0, rest[0] if rest else "../..")
import enainem, enainem._polish as polish, enainem.core as core

changed = []
for module in (polish, core):
    for name, obj in list(vars(module).items()):
        functions = [obj] if inspect.isfunction(obj) else (
            [obj.__init__] if inspect.isclass(obj) and obj.__module__ == module.__name__ else [])
        for function in functions:
            try:
                parameters = list(inspect.signature(function).parameters.values())
            except (TypeError, ValueError):
                continue
            with_default = [p for p in parameters if p.default is not inspect.Parameter.empty
                            and p.kind is p.POSITIONAL_OR_KEYWORD]
            for position, parameter in enumerate(with_default):
                if parameter.name == "target_polish_tau":
                    defaults = list(function.__defaults__)
                    defaults[position] = tau
                    function.__defaults__ = tuple(defaults)
                    changed.append(f"{module.__name__}.{name}")
            if function.__kwdefaults__ and "target_polish_tau" in function.__kwdefaults__:
                function.__kwdefaults__["target_polish_tau"] = tau
                changed.append(f"{module.__name__}.{name}")
if len(setting) > 1:                    # force the start of the second stage
    inner = polish._fit_polished_coordinate_descent

    def forced(*args, **kwargs):
        kwargs["refit_init"] = setting[1]
        return inner(*args, **kwargs)

    polish._fit_polished_coordinate_descent = forced
    core._fit_polished_coordinate_descent = forced
print(f"[default threshold {tau}; second-stage start {setting[1] if len(setting) > 1 else 'as init'}]")
sys.argv = [script] + rest
runpy.run_path(script, run_name="__main__")
