// The ground under fresh water: each kind of water has its own bed, made here from nothing but the place.
//
// The terrain's seabed (sand, megaripples across the swell, seagrass, coral rubble) is the open sea's. Under a
// lake, a river or a marsh the terrain shader hands the fragment to freshBedSurface() instead (world/Terrain.js,
// HAS_FRESH_BED), weighted by how much of each water lies over it (InlandWater's terrainInland):
//
//   river    cobble bars: rounded stones a hand or two across, each its own rock, the odd small boulder among
//            them, dark in the gaps; drifts of sand between the bars; silt settling over everything in the pools.
//   lake     a pale sandy shelf in the shallows with fields of fine wavering ripple marks and scattered pebbles,
//            running down to soft grey-green silt; dark drifts of rotted leaf in the hollows; a green film where
//            light still reaches.
//   wetland  peat and black mud under a litter of sunken leaves lying every way, each at its own stage of rot;
//            rusty floc where iron seeps out of the peat; hummocky.
//
// It returns colour, relief (metres, for the terrain's own bump), roughness and occlusion. Nothing here reads a
// texture or takes a screen derivative, so it can be called from any branch. Every detail fades out as it grows
// smaller than the pixel it is seen through (foot: metres of bed across one pixel) and leaves its average behind:
// stones a hand across, seen at a low angle from ten metres off, would otherwise crawl with moire.
import { ShaderModule, commonModule } from '../engine/webgpu.js';
const BED_WGSL = /* wgsl */`
struct FreshBed { albedo: vec3f, height: f32, rough: f32, ao: f32 };
// how much of a detail some metres across is still to be seen where a pixel covers foot metres of the bed
fn freshSeen( across: f32, foot: f32 ) -> f32 { return 1.0 - smoothstep( across * 0.08, across * 0.3, foot ); }
// The nearest and next nearest of a scatter of points, one to a square: x, y their distances, z the nearest's own number.
fn freshCells( p: vec2f ) -> vec3f {
	let i = floor( p );
	let f = p - i;
	var d1 = 9.0;
	var d2 = 9.0;
	var id = 0.0;
	for ( var y = -1; y <= 1; y++ ) {
		for ( var x = -1; x <= 1; x++ ) {
			let c = vec2f( f32( x ), f32( y ) );
			let hh = hash22( i + c );
			let q = c + 0.5 + ( hh - 0.5 ) * 0.8 - f;
			let d = dot( q, q );
			if ( d < d1 ) { d2 = d1; d1 = d; id = fract( hh.x * 0.731 + hh.y * 0.269 + 0.11 ); } else if ( d < d2 ) { d2 = d; }
		}
	}
	return vec3f( sqrt( d1 ), sqrt( d2 ), id );
}
// A litter of leaves, one to a square at most, each lying its own way: pointed at both ends, a rib down the middle.
// x: whether a leaf lies here, y: that leaf's own number, z: how near its midrib.
fn freshLeaves( p: vec2f ) -> vec3f {
	let i = floor( p );
	let f = p - i;
	var best = vec3f( 0.0 );
	for ( var y = -1; y <= 1; y++ ) {
		for ( var x = -1; x <= 1; x++ ) {
			let c = vec2f( f32( x ), f32( y ) );
			let hh = hash22( i + c );
			let q = c + 0.5 + ( hh - 0.5 ) * 0.9 - f;
			let id = fract( hh.x * 0.731 + hh.y * 0.269 + 0.11 );
			let turn = id * 19.0;
			let r = vec2f( q.x * cos( turn ) + q.y * sin( turn ), q.y * cos( turn ) - q.x * sin( turn ) );
			let half = mix( 0.3, 0.46, fract( id * 7.7 ) );
			let t = r.x / half;
			let m = smoothstep( 0.0, 0.04, 0.42 * half * ( 1.0 - t * t ) - abs( r.y ) ) * step( abs( t ), 1.0 ) * step( 0.3, id );
			if ( m > best.x ) { best = vec3f( m, id, 1.0 - smoothstep( 0.0, 0.035, abs( r.y ) ) ); }
		}
	}
	return best;
}
fn freshRiver( xz: vec2f, depth: f32, dN: vec4f, dM: vec4f, dF: vec4f, foot: f32 ) -> FreshBed {
	// gravel bars and cobble riffles between drifts of sand; silt settles in the pools
	let bars = smoothstep( 0.36, 0.6, dM.w + ( dN.w - 0.5 ) * 0.3 );
	let silt = smoothstep( 1.5, 3.4, depth + ( dM.y - 0.5 ) * 1.2 );
	let stony = bars * ( 1.0 - silt * 0.85 );
	let seenC = freshSeen( 0.23, foot );
	let seenB = freshSeen( 0.7, foot );
	let c1 = freshCells( xz * 4.3 );
	let c2 = freshCells( xz * 1.4 + vec2f( 7.3, 2.9 ) );
	let joint = smoothstep( 0.02, 0.17, c1.y - c1.x );
	let gap = mix( 1.0, joint, seenC );
	let dome = sqrt( max( 1.0 - c1.x * c1.x * 3.0, 0.0 ) ) * joint * seenC;
	let big = step( 0.7, c2.z ) * smoothstep( 0.03, 0.15, c2.y - c2.x ) * seenB;
	let boulder = sqrt( max( 1.0 - c2.x * c2.x * 3.4, 0.0 ) ) * big;
	// each stone its own rock: greys and tans, the odd quartz pebble, the odd ironstone
	var rock = mix( vec3f( 0.17, 0.165, 0.15 ), vec3f( 0.43, 0.37, 0.28 ), fract( c1.z * 7.31 ) );
	rock = mix( rock, vec3f( 0.6, 0.58, 0.52 ), step( 0.9, c1.z ) );
	rock = mix( rock, vec3f( 0.3, 0.13, 0.065 ), step( c1.z, 0.13 ) * 0.8 );
	// from far off the stones run together into their common grey-brown
	rock = mix( vec3f( 0.3, 0.27, 0.215 ), rock, seenC );
	rock = mix( rock, mix( vec3f( 0.2, 0.19, 0.175 ), vec3f( 0.36, 0.33, 0.29 ), fract( c2.z * 5.7 ) ), big * smoothstep( 0.55, 0.35, c2.x ) );
	rock *= ( 0.72 + 0.5 * dN.x ) * mix( 0.42, 1.0, max( gap, big ) );
	// a film of algae on stones lying quiet under deeper water
	rock = mix( rock, vec3f( 0.1, 0.13, 0.05 ), smoothstep( 0.4, 1.6, depth ) * 0.4 * dM.x );
	let grit = mix( vec3f( 0.36, 0.3, 0.19 ), vec3f( 0.25, 0.22, 0.15 ), silt ) * ( 0.8 + 0.35 * dN.z ) * ( 0.9 + 0.2 * dF.z );
	var b: FreshBed;
	b.albedo = mix( grit, rock, stony * mix( 0.8, 1.0, max( dome, boulder ) ) );
	b.height = ( dome * 0.03 + boulder * 0.1 ) * stony + dN.z * 0.004;
	b.rough = mix( 0.8, 0.55, stony );
	b.ao = 1.0 - stony * ( 1.0 - max( gap, big ) ) * 0.5;
	return b;
}
fn freshLake( xz: vec2f, depth: f32, dN: vec4f, dM: vec4f, dF: vec4f, foot: f32 ) -> FreshBed {
	// a pale sandy shelf in the shallows, running down to soft grey-green silt
	let deep = smoothstep( 0.8, 3.2, depth + ( dM.w - 0.5 ) * 1.0 );
	let shelf = vec3f( 0.36, 0.33, 0.25 ) * ( 0.85 + 0.3 * dN.z ) * ( 0.92 + 0.16 * dF.z );
	let ooze = vec3f( 0.13, 0.135, 0.1 ) * ( 0.8 + 0.4 * dM.w );
	var a = mix( shelf, ooze, deep );
	// ripple marks on the shelf, in fields: short, wavering and forked, set by the wind over the water (no swell here)
	let field = smoothstep( 0.38, 0.6, dM.z + ( dN.x - 0.5 ) * 0.4 ) * ( 1.0 - deep ) * freshSeen( 0.12, foot );
	let ph = dot( xz, vec2f( 0.83, 0.56 ) ) * 52.0 + dM.w * 14.0 + dN.w * 6.0 + sin( dot( xz, vec2f( -0.56, 0.83 ) ) * 3.1 + dM.x * 6.0 ) * 1.3;
	let rip = ( sin( ph ) * 0.5 + 0.5 ) * field;
	a *= 1.0 + ( rip - 0.5 * field ) * 0.16;
	// dark drifts of rotted leaf and algae in the hollows
	let drift = smoothstep( 0.55, 0.78, dM.y + ( dN.y - 0.5 ) * 0.5 ) * ( 0.35 + 0.5 * deep );
	a = mix( a, vec3f( 0.05, 0.06, 0.035 ), drift );
	// pebbles scattered on the shelf, of every size, each sitting in its own small shadow
	let c = freshCells( xz * 3.1 + vec2f( 3.7, 1.9 ) );
	let rad = mix( 0.1, 0.3, fract( c.z * 17.3 ) );
	let lies = step( 0.62, c.z ) * ( 1.0 - deep ) * freshSeen( 0.15, foot );
	let pebble = lies * smoothstep( rad, rad * 0.75, c.x );
	a *= 1.0 - lies * smoothstep( rad * 1.6, rad, c.x ) * ( 1.0 - pebble ) * 0.3;
	a = mix( a, mix( vec3f( 0.16, 0.155, 0.14 ), vec3f( 0.42, 0.39, 0.33 ), fract( c.z * 9.7 ) ) * ( 0.75 + 0.5 * dN.x ), pebble );
	// a green film where light still reaches
	let film = smoothstep( 0.5, 2.0, depth ) * ( 1.0 - smoothstep( 4.0, 8.0, depth ) ) * 0.5 * dM.x;
	a = mix( a, a * vec3f( 0.75, 1.0, 0.6 ), film );
	var b: FreshBed;
	b.albedo = a;
	b.height = rip * 0.006 + pebble * 0.03 * sqrt( max( 1.0 - ( c.x / rad ) * ( c.x / rad ), 0.0 ) ) + dN.y * 0.012 * deep + dN.z * 0.003;
	b.rough = mix( 0.82, 0.6, deep );
	b.ao = 1.0 - drift * 0.25;
	return b;
}
fn freshSwamp( xz: vec2f, depth: f32, dN: vec4f, dM: vec4f, dF: vec4f, foot: f32 ) -> FreshBed {
	// peat and black mud
	var a = mix( vec3f( 0.115, 0.08, 0.045 ), vec3f( 0.04, 0.03, 0.02 ), smoothstep( 0.3, 1.6, depth + ( dM.w - 0.5 ) * 0.8 ) );
	a *= 0.75 + 0.5 * dN.y;
	// a litter of sunken leaves lying every way, each at its own stage of rot: ochre, rust, gone black
	let thick = smoothstep( 0.05, 0.4, dM.x + ( dN.w - 0.5 ) * 0.4 );
	let seen = freshSeen( 0.1, foot );
	let leaf = freshLeaves( xz * 7.0 );
	let rot = fract( leaf.y * 13.7 );
	var lc = mix( vec3f( 0.32, 0.2, 0.06 ), vec3f( 0.2, 0.07, 0.03 ), rot );
	lc = mix( lc, vec3f( 0.05, 0.04, 0.03 ), step( 0.7, rot ) );
	lc *= 0.85 + 0.35 * leaf.z;
	let litter = leaf.x * thick * seen;
	a = mix( a, lc, litter * 0.85 );
	// too far off to tell leaf from leaf: the brown they make together
	a = mix( a, vec3f( 0.14, 0.085, 0.035 ), thick * ( 1.0 - seen ) * 0.4 );
	// rusty floc where iron seeps out of the peat
	let floc = smoothstep( 0.62, 0.8, dM.w + ( dF.w - 0.5 ) * 0.3 ) * 0.5;
	a = mix( a, vec3f( 0.33, 0.14, 0.035 ), floc );
	var b: FreshBed;
	b.albedo = a;
	b.height = litter * 0.004 + dN.y * 0.02 + dM.y * 0.03;
	b.rough = 0.55;
	b.ao = 1.0 - ( 1.0 - litter ) * 0.15;
	return b;
}
// inl: how much lake, river and marsh lies over this spot (x, y, z) and their sum (w). dN, dM, dF: the terrain's
// detail samples at three scales (rock, soil, sand, fbm). foot: metres of bed across one pixel. cover: the weed
// the island's generator put on this bed.
fn freshBedSurface( xz: vec2f, depth: f32, inl: vec4f, dN: vec4f, dM: vec4f, dF: vec4f, foot: f32, cover: f32 ) -> FreshBed {
	let sum = max( inl.x + inl.y + inl.z, 1e-3 );
	var o: FreshBed;
	o.albedo = vec3f( 0.0 );
	o.height = 0.0;
	o.rough = 0.0;
	o.ao = 0.0;
	if ( inl.x > 0.004 ) {
		let b = freshLake( xz, depth, dN, dM, dF, foot );
		let k = inl.x / sum;
		o.albedo += b.albedo * k; o.height += b.height * k; o.rough += b.rough * k; o.ao += b.ao * k;
	}
	if ( inl.y > 0.004 ) {
		let b = freshRiver( xz, depth, dN, dM, dF, foot );
		let k = inl.y / sum;
		o.albedo += b.albedo * k; o.height += b.height * k; o.rough += b.rough * k; o.ao += b.ao * k;
	}
	if ( inl.z > 0.004 ) {
		let b = freshSwamp( xz, depth, dN, dM, dF, foot );
		let k = inl.z / sum;
		o.albedo += b.albedo * k; o.height += b.height * k; o.rough += b.rough * k; o.ao += b.ao * k;
	}
	// the shade of the weed standing over it
	o.albedo = mix( o.albedo, o.albedo * vec3f( 0.55, 0.7, 0.45 ), sat( cover ) * 0.45 );
	return o;
}
`;
export const freshBedModule = new ShaderModule( { name: 'freshBed', deps: [ commonModule ], code: BED_WGSL } );
// What the terrain is given as its fresh-water bed (Terrain.freshBed, before finalizeMaterial).
export function createFreshBed() {
	return { modules: [ freshBedModule ] };
}
