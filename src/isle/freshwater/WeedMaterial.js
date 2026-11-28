// How the fresh-water plants and the stones on the bed are drawn: two materials for the island's own renderer.
//
// Plants. Each instance is a root on the bed, a length, the height of the water over it, the way the water runs
// past it, and a colour. The vertex stage walks up the stem in six steps (weedSpine): at each the stem leans by
// the steady pull of the current, by waves running up it, and by its own bent; where it would rise through the
// surface it lies over and trails down the current instead - the canopy. The rest pose (WeedGeometry.js) is then
// hung on that stem, turned to follow it. Blades stream and flutter on top of that.
//
// Both materials are lit by the scene's own lighting, so they take the caustics, the water column's colour and
// the sun's shadows exactly as the bed beside them does (ocean/UnderwaterLighting.js).
import { Vector2 } from '../engine/index.js';
import { UniformBlock, ShaderModule, Material, commonModule } from '../engine/webgpu.js';
const WEED_WGSL = /* wgsl */`
struct WeedSpine { p: vec3f, t: vec3f };
// How a stem leans s metres up it, as a slope: its direction there is ( tilt.x, 1, tilt.y ) made unit.
fn weedTilt( s: f32, L: f32, flow: vec2f, lean: vec2f, phase: f32 ) -> vec2f {
	let t = s / L;
	let run = length( flow );
	// the steady pull of the current takes hold a little way up; the plant's own bent grows toward its tip
	var tilt = lean * ( 0.3 + 0.7 * t ) + flow * ( ( 1.0 - exp( - s * 1.4 ) ) * 2.4 );
	// waves running up the stem: slow and wide in still water, quick and tight in a stream
	let w = frame.time * ( 0.55 + run * 1.7 );
	let amp = ( 0.07 + 0.32 * run + weed.surge ) * smoothstep( 0.0, 0.35, t );
	tilt += vec2f( sin( w + phase - s * 0.9 ), cos( w * 0.83 + phase * 1.7 - s * 0.7 ) ) * amp;
	// the slow heave of the whole water, the same for every plant in it
	return tilt + weed.swell * t;
}
// Where the stem has got to s metres along it, and the way it points there. cap: the surface, above the root.
fn weedSpine( s: f32, L: f32, cap: f32, flow: vec2f, lean: vec2f, phase: f32, stiff: f32 ) -> WeedSpine {
	var p = vec3f( 0.0 );
	var d = vec3f( 0.0, 1.0, 0.0 );
	let ds = s / 6.0;
	let down = normalize( flow + lean * 0.5 + vec2f( 0.0003, 0.0001 ) );
	for ( var i = 0; i < 6; i++ ) {
		let tilt = weedTilt( ( f32( i ) + 0.5 ) * ds, L, flow, lean, phase ) * stiff;
		d = normalize( vec3f( tilt.x, 1.0, tilt.y ) );
		// the canopy: what would rise through the surface lies along it instead, trailing down the current
		let room = cap - 0.02 - p.y;
		let rise = d.y * ds;
		if ( rise > room ) {
			let k = clamp( room / max( rise, 1e-5 ), 0.0, 1.0 );
			let lie = normalize( down + tilt * 0.35 + vec2f( 0.001, 0.0 ) );
			d = normalize( vec3f( lie.x * ( 1.0 - k ) + d.x * k, d.y * k + 1e-4, lie.y * ( 1.0 - k ) + d.z * k ) );
		}
		p += d * ds;
	}
	return WeedSpine( p, d );
}
// The shortest turn that takes straight up onto T, applied to x: how the rest pose follows the stem.
fn weedTurn( x: vec3f, T: vec3f ) -> vec3f {
	let a = vec3f( T.z, 0.0, - T.x );
	return x * T.y + cross( a, x ) + a * ( dot( a, x ) / ( 1.0 + T.y ) );
}
`;
const PLANT_VERTEX = /* wgsl */`
	let species = draw.params.y;                 // 0 kelp, 1 ribbon weed, 2 lily, 3 reed
	let stretch = species > 0.5;
	let root = v.aRoot.xyz;
	let cap = v.aShape.z;
	let size = v.aShape.w;
	let part = v.aAttach.y;
	// grown out of the bed as the eye comes near, so nothing appears all at once at the edge of what is planted
	let away = distance( root.xz, frame.cameraPos.xz );
	let L = v.aRoot.w * ( 1.0 - smoothstep( weed.fadeNear, weed.fadeFar, away ) );
	// the rest pose, turned about the stem
	let cy = cos( v.aShape.x );
	let sy = sin( v.aShape.x );
	let rp = vec3f( v.position.x * cy + v.position.z * sy, v.position.y, v.position.z * cy - v.position.x * sy );
	let rn = vec3f( v.normal.x * cy + v.normal.z * sy, v.normal.y, v.normal.z * cy - v.normal.x * sy );
	let bd = vec2f( v.aBlade.x * cy + v.aBlade.y * sy, v.aBlade.y * cy - v.aBlade.x * sy );
	let phase = v.aShape.y + v.aAttach.z;
	let h = v.aAttach.x;
	var s = min( h, L );
	var ofs = vec3f( rp.x, rp.y - h, rp.z ) * size;
	var live = L > 0.03;
	if ( stretch ) {
		// one unit of rest pose, drawn out to the length this water asks for
		s = h * L;
		ofs = vec3f( rp.x, 0.0, rp.z ) * size;
	} else if ( part > 0.5 ) {
		// blades above where this stipe ends are folded away; the last few under its tip are young and small
		if ( h > L - 0.1 ) { live = false; }
		ofs *= mix( 0.4, 1.0, smoothstep( 0.0, 1.5, L - h ) );
	} else if ( h > L ) {
		ofs = vec3f( 0.0 );
	}
	var world = root;
	var wn = vec3f( 0.0, 1.0, 0.0 );
	if ( live ) {
		let stiff = select( 1.0, 0.14, species > 2.5 );
		let lean = v.aFlow.zw + select( vec2f( 0.0 ), bd * v.aBlade.w, stretch );
		let len = max( L, 0.05 );
		let sp = weedSpine( s, len, cap, v.aFlow.xy, lean, phase, stiff );
		let level = ofs;
		ofs = weedTurn( ofs, sp.t );
		wn = weedTurn( rn, sp.t );
		let u = v.uv.x;
		if ( ! stretch && part > 0.5 && part < 1.5 ) {
			// a kelp blade streams the way the water goes past it, and flutters from stalk to tip
			let Lb = v.aBlade.z * size;
			let cur = v.aFlow.xy * 2.2 + weedTilt( s, len, v.aFlow.xy, vec2f( 0.0 ), phase ) * 0.5;
			let still = normalize( vec3f( bd.x * 0.3, 0.57, bd.y * 0.3 ) );
			let borne = normalize( vec3f( bd.x * 0.3 + cur.x, 0.57, bd.y * 0.3 + cur.y ) );
			ofs += ( borne - still ) * ( Lb * u * u );
			ofs += wn * ( sin( frame.time * 1.7 + phase - u * 6.0 ) * Lb * 0.05 * u );
		} else if ( stretch && part > 0.5 && part < 1.5 ) {
			// a strap leaf ripples along its length
			ofs += wn * ( sin( frame.time * 1.4 + phase - u * 5.0 ) * 0.012 * u * min( L, 1.5 ) * stiff );
		}
		world = root + sp.p + ofs;
		// never up through the surface: the canopy lies along it
		world.y = min( world.y, root.y + cap - 0.015 );
		if ( part > 2.5 ) {
			// a lily pad floats level on the water whatever its stem does, lifting a little as ripples pass
			world = root + vec3f( sp.p.x + level.x, cap + 0.012 + sin( frame.time * 0.9 + phase ) * 0.003, sp.p.z + level.z );
			wn = vec3f( 0.0, 1.0, 0.0 );
		}
	}
	v.useWorld = true;
	v.worldPos = world;
	v.worldNormal = wn;
	o.vPart = part;
	o.vKind = species;
	o.vTone = v.aTint.rgb;
	// darker down among the stems and the holdfast, where less of the sky is seen
	o.vShade = mix( 0.45, 1.0, smoothstep( 0.0, 0.8, world.y - root.y ) );
`;
const PLANT_SURFACE = /* wgsl */`
	let part = in.vs.vPart;
	let kind = in.vs.vKind;
	let tint = in.vs.vTone;
	let u = in.uv.x;
	let w = in.uv.y;
	var albedo = tint;
	var rough = 0.5;
	var through = vec3f( 0.0 );
	var nrm = in.N;
	if ( part > 2.5 ) {
		// a lily pad: glossy and veined above, dull red-brown beneath
		let above = in.V.y > 0.0;
		let vein = smoothstep( 0.92, 1.0, abs( sin( w * 44.0 ) ) ) * u * 0.5;
		let topCol = mix( tint, tint * vec3f( 1.5, 1.35, 0.9 ), vein ) * ( 0.8 + 0.3 * u );
		let underCol = vec3f( 0.16, 0.07, 0.05 ) * ( 0.7 + 0.5 * u );
		albedo = select( underCol, topCol, above );
		rough = select( 0.7, 0.4, above );
		through = tint * vec3f( 0.9, 1.1, 0.35 ) * 0.16;
	} else if ( part > 1.5 ) {
		// the floats: small glossy bladders
		albedo = tint * vec3f( 1.15, 1.05, 0.7 );
		rough = 0.3;
		through = albedo * 0.14;
	} else if ( part > 0.5 ) {
		// a blade: darker toward the stalk and down the middle, finely streaked, paler at its ruffled edges
		let streak = sin( w * 37.0 + sin( u * 11.0 ) * 2.0 ) * 0.06 + 0.97;
		let blotch = sin( u * 23.0 + w * 3.0 ) * sin( u * 7.3 ) * 0.08 + 1.0;
		let middle = 1.0 - pow( max( 1.0 - abs( w ), 0.0 ), 6.0 ) * 0.18;
		let edge = smoothstep( 0.7, 1.0, abs( w ) ) * 0.25 + 1.0;
		let toTip = mix( 0.6, 1.12, smoothstep( 0.0, 0.5, u ) );
		albedo = tint * ( streak * blotch * middle * edge * toTip );
		// reeds bleach toward their tips, out in the air
		albedo = mix( albedo, vec3f( 0.42, 0.34, 0.15 ), select( 0.0, smoothstep( 0.5, 1.0, u ) * 0.4, kind > 2.5 ) );
		// close up, the ruffles and veins tip the light
		let close = smoothstep( 8.0, 1.2, distance( in.P, frame.cameraPos ) );
		let relief = ( sin( u * 26.0 + w * 2.0 ) * w * w * 0.004 + sin( w * 15.0 ) * 0.0005 ) * close;
		nrm = perturbNormalByHeight( in.P, in.N, dpdx( relief ), dpdy( relief ), 1.0 );
		rough = 0.45;
		// light through the blade comes out warmer: the gold of kelp seen against the sun
		through = albedo * vec3f( 1.25, 1.05, 0.55 ) * 0.17;
	} else {
		// stipes and stems
		albedo = tint * vec3f( 0.36, 0.38, 0.48 ) * ( 0.85 + 0.2 * sin( u * 310.0 ) );
		rough = 0.6;
		through = albedo * 0.08;
	}
	s.albedo = albedo;
	s.roughness = rough;
	s.normal = nrm;
	s.translucency = through;
	s.ao = in.vs.vShade;
`;
const PROP_VERTEX = /* wgsl */`
	let root = v.aRoot.xyz;
	let away = distance( root.xz, frame.cameraPos.xz );
	let sc = v.aRoot.w * ( 1.0 - smoothstep( weed.fadeNear, weed.fadeFar, away ) );
	// squashed a little flat, or drawn out along its length (a log), then turned where it lies
	let form = vec3f( 1.0, v.aShape.y, v.aShape.w );
	let cy = cos( v.aShape.x );
	let sy = sin( v.aShape.x );
	let p = v.position * form * sc;
	let n = normalize( v.normal / form );
	v.useWorld = true;
	v.worldPos = root + vec3f( p.x * cy + p.z * sy, p.y, p.z * cy - p.x * sy );
	v.worldNormal = vec3f( n.x * cy + n.z * sy, n.y, n.z * cy - n.x * sy );
	o.vLocal = v.position;
	o.vSeed = v.aShape.z;
	o.vFilm = v.aTint;
	o.vOcc = v.ao;
`;
const PROP_SURFACE = /* wgsl */`
	let lp = in.vs.vLocal;
	let seed = in.vs.vSeed;
	let film = in.vs.vFilm;                      // what settles and grows on it in this water, and how much
	var albedo = vec3f( 0.0 );
	var rough = 0.85;
	if ( draw.params.y < 0.5 ) {
		// each stone its own rock: grey, tan, the odd pale one, mottled and grained
		let mottle = perlin3( lp * 3.1 + seed * 17.0 ) * 0.5 + 0.5;
		let grain = perlin3( lp * 19.0 + seed * 5.0 ) * 0.5 + 0.5;
		albedo = mix( vec3f( 0.16, 0.155, 0.14 ), vec3f( 0.4, 0.35, 0.27 ), fract( seed * 7.31 ) );
		albedo = mix( albedo, vec3f( 0.52, 0.5, 0.45 ), step( 0.88, fract( seed * 3.17 ) ) );
		albedo *= ( 0.7 + 0.45 * mottle ) * ( 0.9 + 0.2 * grain );
	} else {
		// waterlogged wood: nearly black, furrowed along its length
		let furrow = sin( atan2( lp.y, lp.x ) * 9.0 + sin( lp.z * 14.0 + seed * 20.0 ) * 1.5 ) * 0.5 + 0.5;
		albedo = mix( vec3f( 0.035, 0.026, 0.018 ), vec3f( 0.11, 0.075, 0.045 ), furrow * 0.7 + 0.3 * fract( seed * 5.3 ) );
		rough = 0.8;
	}
	// silt and algae settle on whatever faces up
	let top = smoothstep( 0.1, 0.85, in.N.y + perlin3( in.P * 6.0 ) * 0.25 );
	s.albedo = mix( albedo, film.rgb, top * film.a );
	s.roughness = rough;
	s.ao = in.vs.vOcc;
`;
export function createWeedMaterials() {
	const params = new UniformBlock( 'WeedParams', {
		swell: [ 'vec2f', new Vector2() ],
		// plants shrink into the bed between these distances from the eye (metres)
		fadeNear: [ 'f32', 30 ],
		fadeFar: [ 'f32', 36 ],
		surge: [ 'f32', 0 ],
	}, { label: 'weeds' } );
	const module = new ShaderModule( { name: 'weed', deps: [ commonModule ], uniforms: params, uniformName: 'weed', code: WEED_WGSL } );
	const instance = { aRoot: 'vec4f', aShape: 'vec4f', aFlow: 'vec4f', aTint: 'vec4f' };
	const plants = new Material( {
		name: 'FreshwaterPlants',
		side: 'double',
		color: [ 0.16, 0.2, 0.06 ], // what a plant deep under the water looks like from above it (MeshShader's submergedHidden)
		roughness: 0.5,
		modules: [ module ],
		attributes: { aAttach: 'vec4f', aBlade: 'vec4f', ...instance },
		varyings: { vPart: 'f32', vKind: 'f32', vTone: 'vec3f', vShade: 'f32' },
		vertex: PLANT_VERTEX,
		surface: PLANT_SURFACE,
	} );
	const props = new Material( {
		name: 'FreshwaterBedProps',
		color: [ 0.22, 0.21, 0.18 ],
		roughness: 0.85,
		modules: [ module ],
		attributes: { ao: 'f32', ...instance },
		varyings: { vLocal: 'vec3f', vSeed: 'f32', vFilm: 'vec4f', vOcc: 'f32' },
		vertex: PROP_VERTEX,
		surface: PROP_SURFACE,
	} );
	return { params, plants, props };
}
