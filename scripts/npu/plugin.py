"""Generate single-attempt mapping paths without editing the pinned checkout."""
from pathlib import Path

out = Path('local/npu/lib')
src = Path('local/llama/ggml/src/ggml-hexagon/ggml-hexagon.cpp')
source = src.read_text()
mapping = '        int err = fastrpc_mmap('
start = source.index('        if (err != 0) {',source.index(mapping))
end = source.index('        if (err != 0) {',start+1)
if source.count(mapping)!=1 or 'retrying in 100ms' not in source[start:end]:
    raise RuntimeError('unexpected mapping code')
source=source[:start]+source[end:]
if source.count('fastrpc_mmap(')!=1 or 'retrying' in source:
    raise RuntimeError('unexpected second mapping path')
source=source.replace('buffer mapping failed :', 'ZAYA single-attempt buffer mapping failed :')
(out/'standard.cpp').write_text(source)

lines = []
count = 0
for line in source.splitlines(True):
    if 'err = dspqueue_read(' in line or 'err = dspqueue_write(' in line:
        kind = 'read' if 'dspqueue_read(' in line else 'write'
        assert line.rstrip().endswith(');')
        lines.append('const auto zaya_begin = ggml_time_us();\n')
        lines.append(line)
        lines.append('fprintf(stderr, "ZAYA_QUEUE '+kind+' %lld %d\\n", (long long)(ggml_time_us()-zaya_begin), err);\n')
        count += 1
    else:
        lines.append(line)
assert count == 3
(out/'queue.cpp').write_text(''.join(lines))
