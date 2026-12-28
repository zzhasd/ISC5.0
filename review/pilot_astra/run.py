"""Run the offline adapter on the new Astra ballots, isolated from the previous pilot."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"pilot"))
import answer

answer.HERE = HERE
answer.ROLE_ROOT = HERE/"sessions"

if __name__ == "__main__":
    if sys.argv[1:2] == ["coordinate"]:
        del sys.argv[1]
        import coordinate
        coordinate.main()
    else:
        answer.main(model="gpt-6.3-astra",effort="max",rubric="48-24.r2")
