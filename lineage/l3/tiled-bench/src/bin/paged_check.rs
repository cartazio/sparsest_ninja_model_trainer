use tiled_bench::attn_v5::*;
fn sm(s:&mut u64)->u64{*s=s.wrapping_add(0x9E3779B97F4A7C15);let mut z=*s;z=(z^(z>>30)).wrapping_mul(0xBF58476D1CE4E5B9);z=(z^(z>>27)).wrapping_mul(0x94D049BB133111EB);z^(z>>31)}
fn rf(s:&mut u64)->f32{((sm(s)>>40) as f32/(1u64<<24) as f32)-0.5}
fn main(){
    let (n_ctx,d,ns,nw)=(2048usize,64usize,64usize,512usize);
    let scale=1.0/(d as f32).sqrt();
    let mut s=7u64;
    let q:Vec<f32>=(0..n_ctx*d).map(|_|rf(&mut s)).collect();
    let k:Vec<f32>=(0..n_ctx*d).map(|_|rf(&mut s)).collect();
    let v:Vec<f32>=(0..n_ctx*d).map(|_|rf(&mut s)).collect();
    let csr=build_rect_csr(n_ctx,ns,nw);
    let qp=pack_q(&q,n_ctx,d); let kp=pack_k(&k,n_ctx,d);
    let paged=build_paged_kv(&k,&v,n_ctx,d,0xC0FFEE);
    let mut o5=vec![0f32;n_ctx*d]; let mut op=vec![0f32;n_ctx*d];
    unsafe{
        sparse_attention_v5(&csr,&qp,&kp,&v,&mut o5,n_ctx,d,ns,nw,scale);
        sparse_attention_v5_paged(&csr,&qp,&paged,&mut op,n_ctx,d,ns,nw,scale);
    }
    let w=o5.iter().zip(&op).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
    println!("paged vs flat worst err: {w:.3e}");
    assert!(w==0.0,"paged must be bitwise-identical (same op order)");
}
