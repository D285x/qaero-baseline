"""
Save an IBM Quantum API key on this computer under a name (run once per account).

The key is typed into a hidden prompt and stored by qiskit-ibm-runtime in
~/.qiskit/qiskit-ibm.json on your own machine. It never needs to go into code,
a notebook, a chat or a git repository.

    python scripts/save_ibm_account.py --name qaero           # first account
    python scripts/save_ibm_account.py --name qaero2          # second account
    python scripts/save_ibm_account.py --list                 # show saved names and remaining time

Then pick the account per run, for example
    python scripts/sqd_hardware.py submit --space fc --r 4.0 --account qaero2 --confirm
    python run_ibm.py --stage overlap_ref --account qaero2    (STS project)

The default saved account is only changed with --set-default, so accounts used by
other projects are left alone.
"""
import argparse
from getpass import getpass

from qiskit_ibm_runtime import QiskitRuntimeService


def show(name):
    svc = QiskitRuntimeService(name=name) if name else QiskitRuntimeService()
    print(f"  {name or '(default)'}: backends", ", ".join(b.name for b in svc.backends()))
    try:
        print("    usage:", svc.usage())
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="qaero", help="name to save the account under (default: qaero)")
    ap.add_argument("--set-default", action="store_true", help="also make this the default saved account")
    ap.add_argument("--list", action="store_true", help="list saved accounts and their usage, then exit")
    a = ap.parse_args()

    if a.list:
        saved = QiskitRuntimeService.saved_accounts()
        print("Saved accounts:", ", ".join(saved) or "none")
        for name in saved:
            try:
                show(name)
            except Exception as exc:
                print(f"  {name}: could not connect ({exc})")
        return

    token = getpass(f"IBM Quantum API key for '{a.name}' (input hidden): ").strip().strip('"').strip("'")
    print(f"Received key: {len(token)} characters, {token[:4]}...{token[-4:]}")
    if len(token) != 44 or token.lower().startswith("crn:"):
        print("Warning: IBM Cloud API keys are 44 characters and do not start with 'crn:'. "
              "Check that you pasted the API key, not the CRN.")
    instance = input("Instance CRN (copy from the dashboard 'CRN' button; Enter to skip): ").strip() or None
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token=token, instance=instance,
                                      name=a.name, plans_preference=["open"],
                                      set_as_default=a.set_default, overwrite=True)
    try:
        show(a.name)
    except Exception as exc:
        raise SystemExit(f"\nIBM rejected the key ({exc}).\n"
                         "Create a new key on the dashboard (API key > Create), copy it, and run this again.\n"
                         "In the WSL terminal paste with right-click or Ctrl+Shift+V (Ctrl+V does not paste).")
    print(f"Saved as '{a.name}'.")


if __name__ == "__main__":
    main()
