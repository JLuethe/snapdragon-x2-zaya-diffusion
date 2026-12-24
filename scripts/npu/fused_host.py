"""Link the QKV dispatch plugin beside its matching private DSP build."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

out=Path(sys.argv[1]).resolve()
if out.parent!=Path('local/npu').resolve() or not out.name.startswith('fused.'):
    raise ValueError('expected private DSP directory')
skel=out/'libggml-htp-v81.so'
if not skel.is_file() or not (out/'fused.obj').is_file():
    raise ValueError('missing fused DSP')
os.umask(0o077)
src=Path('local/llama/ggml')
htp=src/'src/ggml-hexagon'
inc=Path(os.environ.get('HEXAGON_SDK_ROOT',Path.home()/'Code/qvac-a16/hexagon-sdk'))/'incs'
safe=Path('local/npu/safe')
def edit(text,anchor,code):
    if text.count(anchor)!=1:
        raise ValueError(anchor)
    return text.replace(anchor,code)
def compile_unit(name,source):
    path=out/(name+'.cpp')
    path.write_text(source)
    obj=path.with_suffix('.o')
    subprocess.run(['c++','-O2','-DNDEBUG','-std=c++17','-fPIC','-DGGML_BACKEND_DL','-DGGML_BACKEND_BUILD',
                    *['-I'+str(d) for d in [src/'include',src/'src',htp,htp/'htp','local/hexagon/dsp',inc,inc/'stddef']],
                    '-c',path,'-o',obj],check=True)
    return obj

host=Path('local/npu/lib/standard.cpp').read_text()
if 'ZAYA single-attempt buffer mapping failed' not in host or 'retrying' in host:
    raise ValueError('single-attempt host required')
anchor='static void ggml_hexagon_graph_repack('
host=edit(host,anchor,r'''
static bool zaya_qkv(const ggml_tensor * n) {
    if (n->op!=GGML_OP_MUL_MAT) return false;
    const auto * w=n->src[0];
    static const int layers=[] {
        const char * str=getenv("ZAYA_FUSED_LAYERS");
        return str?atoi(str):0;
    }();
    int layer=-1, end=0;
    char role=0;
    if (sscanf(w->name,"blk.%d.attn_%c.weight%n",&layer,&role,&end)!=2 ||
        !end || w->name[end] || layer<0 || layer>=layers ||
        (role!='q' && role!='k' && role!='v')) return false;
    static const char * roles=getenv("ZAYA_FUSED_ROLES");
    if (roles && !strchr(roles,role)) return false;
    GGML_ASSERT(w->ne[0]==2048 && w->ne[1]==(role=='q'?1024:256) &&
                (w->type==GGML_TYPE_Q4_K || w->type==GGML_TYPE_Q6_K) &&
                ggml_is_contiguous(w) && !ggml_hexagon_tensor_is_tiled(w));
    return true;
}

'''+anchor)
anchor='            ggml_hexagon_tensor_repack(n->src[0], sess);'
host=edit(host,anchor,'            if (!zaya_qkv(n)) ggml_hexagon_tensor_repack(n->src[0], sess);')
anchor='            ggml_hexagon_graph_append_opnode(sess, nodes, std::move(node));'
host=edit(host,anchor,'''            if (zaya_qkv(n)) node.params[15]=0x5a515638;
'''+anchor)
host=edit(host,'        htp_lower_graph(sess, graph, nodes);',r'''
        // Protect the projections and their common normalized input from F16 lowering.
        // Restore flags before the scheduler sees the graph again.
        std::vector<std::pair<ggml_tensor *,int>> saved;
        for (auto & node:nodes) {
            if (node.params[15]!=0x5a515638) continue;
            GGML_ASSERT(node.opcode==HTP_OP_MUL_MAT && node.inputs.size()==2);
            auto * t=const_cast<ggml_tensor *>(node.node);
            for (auto * keep:{t,t->src[1]}) {
                saved.emplace_back(keep,keep->flags);
                keep->flags |= GGML_TENSOR_FLAG_OUTPUT;
            }
        }
        htp_lower_graph(sess, graph, nodes);
        for (auto it=saved.rbegin();it!=saved.rend();++it) it->first->flags=it->second;
        for (const auto & node:nodes) {
            if (node.params[15]!=0x5a515638) continue;
            GGML_ASSERT(zaya_qkv(node.node) && node.inputs.size()==2 &&
                node.inputs[1]->type==GGML_TYPE_F32 && node.node->type==GGML_TYPE_F32);
        }
''')
fusion=(htp/'htp-fusion.cpp').read_text()
anchor='bool htp_fusion_try_fuse(const struct ggml_hexagon_session * sess, struct htp_opnode & prev, const struct htp_opnode & cur) {'
fusion=edit(fusion,anchor,anchor+'\n    if (prev.params[15]==0x5a515638 || cur.params[15]==0x5a515638) return false;')
anchor='        const auto * cur_kp = nodes[c].kparams<htp_mm_kernel_params>();'
fusion=edit(fusion,anchor,'        if (nodes[c].params[15]==0x5a515638) continue;\n'+anchor)
op=(htp/'htp-opnode.cpp').read_text()
anchor='static std::string format_kernel_params(const htp_opnode & node) {'
op=edit(op,anchor,anchor+'\n    if (node.params[15]==0x5a515638) return "hvx-zaya-q8k nhvx 8 vtcm 737280";')
objects=[compile_unit('dispatch',host),compile_unit('fusion',fusion),compile_unit('profile',op)]
plugin=out/'libggml-hexagon.so'
subprocess.run(['c++','-shared',*objects,*[safe/(name+'.o') for name in ('default','htp-drv','htp-lower','htp-repack')],
                'local/hexagon/htp_iface_stub.o','-Lbuild/bin','-lggml-base','-ldl','-pthread','-o',plugin],check=True)
(out/'build.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in [plugin,skel]))
