from pathlib import Path

import nbformat
from nbclient import NotebookClient

path = Path(__file__).resolve().parent / 'preprocessing' / 'Eksperimen_Muhammad-Habib-Rafi.ipynb'
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=600, kernel_name='sml312', resources={'metadata': {'path': str(path.parent)}}).execute()
cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
assert all(cell.execution_count is not None for cell in cells)
assert not any(output.output_type == 'error' for cell in cells for output in cell.outputs)
nbformat.write(notebook, path)
print(f'Executed all {len(cells)} code cells successfully.')
