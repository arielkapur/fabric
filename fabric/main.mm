#import <Cocoa/Cocoa.h>
#import <MetalKit/MetalKit.h>
#import <CoreGraphics/CoreGraphics.h>
#include <simd/simd.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>

using V = simd_float3;
struct Camera {
    V position = {1,1,1};
    float fov=120.f, targetFov=120.f;
    void zoom(float delta) {
        targetFov=std::clamp(targetFov-delta,0.01f,360.f);
    }
    float projection() const { return 1.f/tanf(fov*float(M_PI/360)); }
    bool key[128]={}, shift=false, control=false;
    simd_float4 start={}, target={}, velocity={};
    float elapsed=0;
    void modifiers(NSEventModifierFlags flags) {
        // macOS combines the left and right keys for each modifier.
        shift = (flags & NSEventModifierFlagShift) != 0;
        control = (flags & NSEventModifierFlagControl) != 0;
    }
    void clearInput() {
        std::fill_n(key,128,false);
        start=target=velocity=simd_float4{};
        elapsed=0;
        lookDelta=fastRate=tailRate=simd_float2{};
        modifiers(0);
    }
    simd_quatf orientation = simd_mul(simd_quaternion(-.45f,V{0,1,0}),
                                      simd_quaternion(-.22f,V{1,0,0}));

    V forward() const { return simd_act(orientation,V{0,0,-1}); }
    V right() const { return simd_act(orientation,V{1,0,0}); }
    simd_float2 lookDelta={}, fastRate={}, tailRate={};

    void look(float dx, float dy) {
        // Use the current zoom once, before easing the gesture.
        float scale = fov >= 120.f ? 1.f : tanf(fov*float(M_PI/360))/tanf(float(M_PI/3));
        lookDelta+=simd_float2{dx,dy}*(.003f*scale);
    }
    void easeLook(float dt) {
        constexpr float attack=.040f, release=.110f; // seconds
        if(dt<=0) return;
        auto rate=lookDelta/dt;
        lookDelta={};
        // Integrate two exponential responses exactly. Their weights sum
        // to one so the softer release adds no extra angle to a swipe.
        auto integrate=[&](simd_float2 &speed,float tau) {
            auto change=(rate-speed)*(-expm1f(-dt/tau));
            speed+=change;
            auto angle=rate*dt-change*tau;
            if(simd_length(rate)==0 && simd_length(speed)<.0001f) {
                angle+=speed*tau;
                speed={};
            }
            return angle;
        };
        auto turn=.8f*integrate(fastRate,attack)+.2f*integrate(tailRate,release);
        if(simd_length(turn)==0) return;
        // Post-multiply to turn about the camera's own up and right axes.
        auto yaw=simd_quaternion(-turn.x,V{0,1,0});
        auto pitch=simd_quaternion(-turn.y,V{1,0,0});
        orientation=simd_normalize(simd_mul(orientation,simd_mul(yaw,pitch)));
    }
    void move(float dt) {
        easeLook(dt);
        fov+=(targetFov-fov)*(1.f-expf(-16.f*dt));
        // Mac physical key codes for W/S, D/A and arrows.
        constexpr float rollDegreesPerSecond = 90.f;
        float roll = float(key[2]-key[0]); // D tilts right, A tilts left
        if (roll != 0) {
            float angle = roll * rollDegreesPerSecond * float(M_PI/180) * dt;
            auto turn = simd_quaternion(angle,V{0,0,-1}); // local forward
            orientation = simd_normalize(simd_mul(orientation,turn));
        }
        // Smooth the controls along local right, up, forward and world down.
        constexpr float settle = .4f;
        constexpr float boostMultiplier = 4.f;
        float speed = 3.f * (shift ? boostMultiplier : 1.f);
        simd_float4 input={float(key[124]-key[123]), // right/left arrows
                 float(key[126]-key[125]),float(key[13]-key[1]),float(control)};
        auto goal=simd_length(input)>0 ? simd_normalize(input)*speed : simd_float4{};
        if (simd_distance(goal,target)>0) {
            start=velocity;
            target=goal;
            elapsed=0;
        }
        // Integrate smoothstep so a frame crossing the end also gets cruise time.
        float a=elapsed/settle;
        float step=std::min(dt,settle-elapsed);
        elapsed=std::min(elapsed+dt,settle);
        float b=elapsed/settle;
        auto area=[](float t){ return t*t*t*(1.f-.5f*t); };
        auto travel=start*step+(target-start)*(settle*(area(b)-area(a)))+target*(dt-step);
        velocity=b>=1 ? target : start+(target-start)*(b*b*(3-2*b));
        V up=simd_cross(right(),forward());
        V direction=right()*travel.x+up*travel.y+forward()*travel.z-V{0,travel.w,0};
        if(simd_length(direction)>1e-8f)
            position+=simd_normalize(direction)*simd_length(travel);
    }
};
static Camera camera;
static bool smokeTest = false;

// Each pair is a line. Coordinates use arbitrary units.
struct GridSettings {
    float start=0, end=512, edge=512, spacing=4;
    NSString *error() const {
        if(!std::isfinite(start) || !std::isfinite(end) || !std::isfinite(edge) || !std::isfinite(spacing))
            return @"Enter finite numbers only.";
        if(start<0 || end<=start) return @"Use 0 ≤ fade start < fade end.";
        if(edge<=0 || spacing<=0) return @"Edge and spacing must be positive.";
        if(end>edge) return @"Fade end must not exceed edge.";
        // Reserve headroom for squared distances and the camera's near plane.
        if(std::max(edge,spacing)>sqrtf(FLT_MAX)/8 || end<=.005f)
            return @"Reduce scale or set fade end above 0.005 (near clip).";
        if(double(edge)/spacing>160) return @"density warning";
        if(end-start<std::max(edge,spacing)*1e-6f) return @"Widen the fade range for precision.";
        return nil;
    }
};

static constexpr GridSettings fabric{};

// Only sample whole grid intersections. At most 129³ candidates per draw.
struct PointLayout {
    int stride, side;
    explicit PointLayout(GridSettings g) {
        double cells=double(g.end)/g.spacing;
        stride=std::max(1,int(ceil(cells/64)));
        side=2*int(ceil(cells/stride))+1;
    }
    int count() const { return side*side*side; }
};

// Integer steps avoid cumulative rounding. At most 3 × 321² lines.
// // grid function starts here
static id<MTLBuffer> grid(id<MTLDevice> device, GridSettings g) {
    if(g.error()) return nil;
    int n=int(ceil(double(g.edge)/g.spacing));
    int vertices=6*(2*n+1)*(2*n+1);
    auto buffer=[device newBufferWithLength:vertices*sizeof(V) options:MTLResourceStorageModeShared];
    if(!buffer) return nil;
    auto out=static_cast<V*>(buffer.contents);
    // The block extends past the fade radius even halfway between cells.
    float e=g.edge+.5f*g.spacing;
    for(int i=-n;i<=n;i++) for(int j=-n;j<=n;j++) {
        float a=i*g.spacing,b=j*g.spacing;
        *out++=V{-e,a,b}; *out++=V{e,a,b};
        *out++=V{a,-e,b}; *out++=V{a,e,b};
        *out++=V{a,b,-e}; *out++=V{a,b,e};
    }
    return buffer;
}

// Keep the shader near zero. The threshold pattern repeats every four cells.
static void gridOrigin(V eye,float spacing,V &offset,V &phase) {
    for(int i=0;i<3;i++){
        double local=std::remainder(double(eye[i]),4.0*spacing);
        double cell=std::round(local/spacing);
        offset[i]=float(local-cell*spacing);
        phase[i]=float(cell);
    }
}
constexpr float panelWidth=116, labelHeight=24, margin=8, panelGap=6;

// Project the three world-aligned great circles into camera space.
struct Compass {
    id<MTLBuffer> dots=nil;
    NSUInteger count=0;
    simd_float4 previous={};
    float scale=0;
    void update(id<MTLDevice> device,simd_quatf orientation,float backing) {
        if(scale==backing && simd_equal(previous,orientation.vector)) return;
        previous=orientation.vector;
        scale=backing;
        int w=ceil(panelWidth*scale), h=w;
        count=w*h;
        dots=[device newBufferWithLength:count*sizeof(V) options:MTLResourceStorageModeShared];
        auto pixels=static_cast<V*>(dots.contents);
        for(int y=0;y<h;y++) for(int x=0;x<w;x++)
            pixels[y*w+x]=V{x+margin*scale+.5f,y+(margin+labelHeight+panelGap)*scale+.5f,0};

        // Stamp square pixels in logical points relative to the panel center.
        auto stamp=[&](float x,float y,float ink){
            int left=roundf(w*.5f+(x-.5f)*scale), bottom=roundf(h*.5f+(y-.5f)*scale);
            for(int j=bottom;j<bottom+scale;j++) for(int i=left;i<left+scale;i++)
                if(i>=0 && i<w && j>=0 && j<h) pixels[j*w+i].z=ink;
        };
        // X, Y and Z are the normals of the red, green and blue rings.
        V axis[3];
        for(int i=0;i<3;i++){
            V world={}; world[i]=1;
            axis[i]=simd_act(simd_conjugate(orientation),world);
        }
        float radius=std::min(35.f,panelWidth*.5f-4.f);
        for(int i=2;i>=0;--i){
            V u=axis[(i+1)%3], v=axis[(i+2)%3];
            for(int k=0;k<720;k++){
                float angle=k*float(2*M_PI/720);
                V point=radius*(cosf(angle)*u+sinf(angle)*v);
                stamp(point.x,point.y,i+2);
            }
        }
    }
};

// Rasterize only when the displayed hundredth or backing scale changes.
struct FovLabel {
    NSString *text=nil;
    float scale=0;
    id<MTLBuffer> dots=nil;
    NSUInteger count=0;

    void update(id<MTLDevice> device,float fov,float backing) {
        NSString *next=[NSString stringWithFormat:@"fov: %.2f°",fov];
        if(scale==backing && [next isEqualToString:text]) return;
        text=next;
        scale=backing;
        int w=ceil(panelWidth*scale), h=ceil(labelHeight*scale);
        std::vector<unsigned char> mask(w*h);
        auto gray=CGColorSpaceCreateDeviceGray();
        auto ctx=CGBitmapContextCreate(mask.data(),w,h,8,w,gray,kCGImageAlphaNone);
        CGColorSpaceRelease(gray);
        [NSGraphicsContext saveGraphicsState];
        [NSGraphicsContext setCurrentContext:[NSGraphicsContext graphicsContextWithCGContext:ctx flipped:NO]];
        NSFont *font=[NSFont systemFontOfSize:11*scale];
        [text drawAtPoint:NSMakePoint(6*scale,3*scale)
           withAttributes:@{NSFontAttributeName:font, NSForegroundColorAttributeName:NSColor.whiteColor}];
        [NSGraphicsContext restoreGraphicsState];
        CGContextRelease(ctx);
        // Center the visible ink, ignoring the font's side bearings and baseline.
        int left=w, right=-1, top=h, bottom=-1;
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            if(mask[y*w+x]<128) continue;
            left=std::min(left,x); right=std::max(right,x);
            top=std::min(top,y); bottom=std::max(bottom,y);
        }
        int dx=(w-1-left-right)/2, dy=(h-1-top-bottom)/2;
        std::vector<simd_float3> pixels;
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            int u=x-dx, v=y-dy;
            bool ink=u>=0 && u<w && v>=0 && v<h && mask[v*w+u]>=128;
            pixels.push_back(simd_float3{x+margin*scale+.5f,h-y+margin*scale-.5f,float(ink)});
        }
        count=pixels.size();
        dots=[device newBufferWithBytes:pixels.data() length:count*sizeof(simd_float3) options:MTLResourceStorageModeShared];
    }
};

@interface World : NSWindow <MTKViewDelegate,NSWindowDelegate,NSTextFieldDelegate> { //metal management - Objective C - @ call
    id<MTLCommandQueue> queue; //line to GPU
    FovLabel label;
    Compass compass;
    id<MTLRenderPipelineState> hud;
    id<MTLRenderPipelineState> pipeline; //draw recipie for metal -->
    id<MTLBuffer> lines;
    NSUInteger count;
    GridSettings settings;
    NSSegmentedControl *tabs;
    NSView *hudPage, *settingsPage;
    NSTextField *presetName;
    NSTextField *fields[4], *feedback;
    NSSlider *sliders[4];
    BOOL captured, paused, pointMode; // zero initially: V
    float hudOpacity;
    NSButton *quitButton, *showHUD;
    NSPopUpButton *backgroundChoice, *textChoice;
    NSBox *pausePanel;
    std::chrono::steady_clock::time_point last;
}
@end

@implementation World
- (void)capture:(BOOL)on {
    if (smokeTest || captured==on) return;
    captured=on;
    CGAssociateMouseAndMouseCursorPosition(!on);
    if(on) [NSCursor hide];
    else {
        [NSCursor unhide];
        camera.clearInput();
    }
}
- (void)windowDidBecomeKey:(NSNotification*)n { if(!paused) [self capture:YES]; }
- (void)windowDidResignKey:(NSNotification*)n { [self capture:NO]; }
- (void)windowWillClose:(NSNotification*)n { [self capture:NO]; [NSApp terminate:nil]; }
- (void)sendEvent:(NSEvent*)e {
    if(e.type==NSEventTypeKeyDown && (e.modifierFlags & NSEventModifierFlagCommand)
       && [e.charactersIgnoringModifiers.lowercaseString isEqualToString:@"q"]) {
        [self performClose:nil];
        return;
    }
    if((e.type==NSEventTypeKeyDown || e.type==NSEventTypeKeyUp) && e.keyCode==53) {
        if(e.type==NSEventTypeKeyDown && !e.isARepeat) {
            [self makeFirstResponder:nil];
            paused=!paused;
            camera.clearInput();
            camera.targetFov=camera.fov;
            pausePanel.hidden=!paused;
            [self capture:!paused];
        }
        return;
    }
    if((e.type==NSEventTypeKeyDown || e.type==NSEventTypeKeyUp) && e.keyCode==4
       && !(e.modifierFlags & NSEventModifierFlagCommand)) {
        if(e.type==NSEventTypeKeyDown && !e.isARepeat)
            showHUD.state=showHUD.state==NSControlStateValueOn ? NSControlStateValueOff : NSControlStateValueOn;
        return;
    }
    if(paused) { [super sendEvent:e]; return; }
    if(!captured) {
        if(e.type==NSEventTypeLeftMouseDown && NSPointInRect(e.locationInWindow,self.contentView.bounds))
            [self capture:YES];
        else [super sendEvent:e];
        return;
    }
    switch(e.type) {
        case NSEventTypeMouseMoved:
        case NSEventTypeLeftMouseDragged:
        case NSEventTypeRightMouseDragged:
            camera.look(e.deltaX,e.deltaY);
            break;
        case NSEventTypeFlagsChanged:
            camera.modifiers(e.modifierFlags);
            break;
        case NSEventTypeKeyDown:
        case NSEventTypeKeyUp:
            if(e.modifierFlags & NSEventModifierFlagCommand) { [super sendEvent:e]; return; }
            if(e.keyCode==9 || e.keyCode==35) { // V or P, only during flight
                if(e.type==NSEventTypeKeyDown && !e.isARepeat) pointMode=e.keyCode==35;
                return;
            }
            if(e.keyCode<128) camera.key[e.keyCode]=e.type==NSEventTypeKeyDown;
            break;
        case NSEventTypeScrollWheel: {
            float delta=e.scrollingDeltaY*(e.isDirectionInvertedFromDevice?-1:1);
            float scale=e.hasPreciseScrollingDeltas?.08f:3.f;
            camera.zoom(delta*scale);
            break;
        }
        default: [super sendEvent:e];
    }
}

- (void)switchPage:(NSSegmentedControl*)sender {
    [self makeFirstResponder:nil];
    hudPage.hidden=sender.selectedSegment!=0;
    settingsPage.hidden=!hudPage.hidden;
}
- (void)refreshPreset {
    const float expected[]={fabric.start,fabric.end,fabric.edge,fabric.spacing};
    bool match=true;
    for(int i=0;i<4;i++){
        NSScanner *scanner=[NSScanner scannerWithString:fields[i].stringValue];
        double value=0;
        if(![scanner scanDouble:&value] || !scanner.isAtEnd || value!=expected[i]) match=false;
    }
    presetName.stringValue=match ? @"Preset: Fabric" : @"Preset: Custom";
}
- (void)resetFabric:(id)sender {
    [self makeFirstResponder:nil];
    const float values[]={fabric.start,fabric.end,fabric.edge,fabric.spacing};
    for(int i=0;i<4;i++){
        fields[i].stringValue=[NSString stringWithFormat:@"%g",values[i]];
        sliders[i].doubleValue=values[i];
    }
    [self refreshPreset];
    feedback.textColor=NSColor.labelColor;
    feedback.stringValue=@"Press Apply to update the grid.";
}
- (void)gridSlider:(NSSlider*)slider {
    fields[slider.tag].stringValue=[NSString stringWithFormat:@"%.7g",slider.doubleValue];
    [self refreshPreset];
    feedback.textColor=NSColor.labelColor;
    feedback.stringValue=@"Press Apply to update the grid.";
}
- (void)controlTextDidChange:(NSNotification*)note {
    NSTextField *field=note.object;
    NSSlider *slider=sliders[field.tag];
    double value=field.stringValue.doubleValue;
    if(std::isfinite(value)) slider.doubleValue=std::clamp(value,slider.minValue,slider.maxValue);
    [self refreshPreset];
    feedback.textColor=NSColor.labelColor;
    feedback.stringValue=@"Press Apply to update the grid.";
}
- (void)applyGrid:(id)sender {
    if(!paused) return;
    [self refreshPreset];
    feedback.textColor=NSColor.labelColor;
    float values[4];
    for(int i=0;i<4;i++){
        NSString *text=fields[i].stringValue;
        NSScanner *scanner=[NSScanner scannerWithString:text];
        double value=0;
        if(![scanner scanDouble:&value] || !scanner.isAtEnd ||
           !std::isfinite(value) || value<0 || value>FLT_MAX || (value>0 && value<FLT_MIN)) {
            feedback.stringValue=@"Enter finite, nonnegative numbers in float range.";
            return;
        }
        values[i]=float(value);
    }
    GridSettings next{values[0],values[1],values[2],values[3]};
    if(NSString *error=next.error()) {
        if([error isEqualToString:@"density warning"]) feedback.textColor=NSColor.redColor;
        feedback.stringValue=error;
        return;
    }
    if(next.edge!=settings.edge || next.spacing!=settings.spacing) {
        auto replacement=grid(queue.device,next);
        if(!replacement) { feedback.stringValue=@"Buffer unavailable. Try wider spacing."; return; }
        lines=replacement;
        count=lines.length/sizeof(V);
    }
    settings=next;
    feedback.stringValue=[NSString stringWithFormat:@"Applied · %lu lines",count/2];
}
- (void)updateMenuAppearance:(id)sender {
    BOOL dark=backgroundChoice.indexOfSelectedItem==1;
    pausePanel.appearance=[NSAppearance appearanceNamed:dark ? NSAppearanceNameDarkAqua : NSAppearanceNameAqua];
    pausePanel.fillColor=dark ? NSColor.blackColor : NSColor.whiteColor;
    pausePanel.needsDisplay=YES;
}
- (void)advanceHUD:(float)dt {
    constexpr float fadeSeconds=.120f;
    float direction=showHUD.state==NSControlStateValueOn ? 1.f : -1.f;
    hudOpacity=std::clamp(hudOpacity+direction*dt/fadeSeconds,0.f,1.f);
}
- (void)setup:(MTKView*)view {
    auto device=view.device;
    queue=[device newCommandQueue];
    settings=fabric;
    lines=grid(device,settings);
    count=lines.length/sizeof(V);
    // Project world coordinates onto the camera's right, up and forward axes.
    const char *source=R"metal(
    #include <metal_stdlib>
    using namespace metal;
    struct Output { float4 position [[position]]; float size [[point_size]]; float3 relative; float3 world; };
    vertex Output project(uint i [[vertex_id]], device const float3 *points [[buffer(0)]],
                          constant float3 *frame [[buffer(1)]]) {
        uint side=uint(frame[6].x);
        float3 local;
        if(side>0) {
            // Decode a centered lattice directly from the vertex ID.
            uint3 index=uint3(i%side,(i/side)%side,i/(side*side));
            local=(float3(index)-float(side/2))*frame[4].z;
        } else {
            local=points[i];
        }
        float3 p=local-frame[0];
        float z=dot(p,frame[3]);
        float x=dot(p,frame[1])*frame[4].x;
        float y=dot(p,frame[2]);
        return {float4(x*frame[4].y,y*frame[4].y,z-.005,z),1,p,local/frame[4].z+frame[5]};
    }
    fragment float4 paint(Output in [[stage_in]], constant float2 &fade [[buffer(0)]]) {
        // Quarter-cell segments in world space. Each axis visits
        // all 16 thresholds in four cells, including at negative XYZ.
        int3 cell=int3(floor(in.world*4.0f+0.5f));
        int rank=(5*cell.x+7*cell.y+11*cell.z)&15;
        float threshold=(float(rank)+0.5f)/16.0f;
        float density=1.0f-smoothstep(fade.x,fade.y,length(in.relative));
        if(density<=threshold) discard_fragment();
        return float4(1.0f);
    }

    // One point per HUD pixel. Measure Y from the bottom edge.
    struct Dot { float4 position [[position]]; float size [[point_size]]; float ink [[flat]]; };
    vertex Dot labelVertex(uint i [[vertex_id]],device const float3 *dots [[buffer(0)]],
                           constant float2 &viewport [[buffer(1)]]) {
        float2 uv=dots[i].xy/viewport;
        return {float4(2*uv.x-1,2*uv.y-1,0,1),1,dots[i].z};
    }
    fragment float4 labelColor(Dot in [[stage_in]], constant uint &solid [[buffer(0)]], constant uint &color [[buffer(1)]]) {
        // Leave the world untouched between glyphs and rings.
        if(in.ink==0) {
            if(!solid) discard_fragment();
            return float4(float3(solid==2 ? 1.0f : 0.0f),1);
        }
        if(in.ink==1) return float4(color==0 || color>=4, color==1 || color==3 || color==5, color>=2 && color<=4, 1);
        return float4(in.ink==2, in.ink==3, in.ink==4, 1);
    }
    )metal";
    NSError *error=nil;
    auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&error];
    if(!lib) { NSLog(@"%@",error); exit(1); }
    auto desc=[MTLRenderPipelineDescriptor new];
    view.sampleCount=1;
    view.colorPixelFormat=MTLPixelFormatBGRA8Unorm;
    view.framebufferOnly=!smokeTest;
    if(smokeTest && getenv("FABRIC_ODD")) {
        view.autoResizeDrawable=NO;
        view.drawableSize=CGSizeMake(999,701);
    }
    desc.vertexFunction=[lib newFunctionWithName:@"project"];
    desc.colorAttachments[0].pixelFormat=view.colorPixelFormat;
    // Keep the brightest grid line at crossings. Draw the marker opaque.
    desc.fragmentFunction=[lib newFunctionWithName:@"paint"];
    pipeline=[device newRenderPipelineStateWithDescriptor:desc error:&error];
    if(!pipeline || !queue || !lines) { NSLog(@"Metal setup failed %@",error); exit(1); }
    desc.vertexFunction=[lib newFunctionWithName:@"labelVertex"];
    desc.fragmentFunction=[lib newFunctionWithName:@"labelColor"];
    // Only the overlay uses constant-alpha blending.
    auto attachment=desc.colorAttachments[0];
    attachment.blendingEnabled=YES;
    attachment.sourceRGBBlendFactor=MTLBlendFactorBlendAlpha;
    attachment.destinationRGBBlendFactor=MTLBlendFactorOneMinusBlendAlpha;
    hud=[device newRenderPipelineStateWithDescriptor:desc error:&error];
    if(!hud) { NSLog(@"%@",error); exit(1); }
    last=std::chrono::steady_clock::now();
    view.clearColor=MTLClearColorMake(0,0,0,1);
    quitButton=[NSButton buttonWithTitle:@"Quit" target:self action:@selector(performClose:)];
    showHUD=[NSButton checkboxWithTitle:@"HUD on/off" target:nil action:NULL];
    showHUD.state=NSControlStateValueOff;
    pausePanel=[[NSBox alloc] initWithFrame:NSMakeRect(NSMidX(view.bounds)-220,NSMidY(view.bounds)-165,440,330)];
    self.contentMinSize=NSMakeSize(456,346);
    pausePanel.boxType=NSBoxCustom;
    pausePanel.titlePosition=NSNoTitle;
    hudOpacity=0.f;
    pausePanel.contentViewMargins=NSZeroSize;
    pausePanel.autoresizingMask=NSViewMinXMargin|NSViewMaxXMargin|NSViewMinYMargin|NSViewMaxYMargin;
    tabs=[NSSegmentedControl segmentedControlWithLabels:@[@"HUD",@"Settings"]
        trackingMode:NSSegmentSwitchTrackingSelectOne target:self action:@selector(switchPage:)];
    tabs.frame=NSMakeRect(104,285,232,29);
    tabs.selectedSegment=0;
    [pausePanel.contentView addSubview:tabs];
    hudPage=[[NSView alloc] initWithFrame:NSMakeRect(70,50,300,228)];
    settingsPage=[[NSView alloc] initWithFrame:NSMakeRect(0,50,438,228)];
    [pausePanel.contentView addSubview:hudPage];
    [pausePanel.contentView addSubview:settingsPage];
    settingsPage.hidden=YES;
    [hudPage addSubview:showHUD];
    showHUD.frame=NSMakeRect(15,160,ceil(showHUD.fittingSize.width),22);
    NSTextField *hint=[NSTextField labelWithString:@"(press H to toggle)"];
    hint.font=showHUD.font;
    hint.textColor=NSColor.secondaryLabelColor;
    [hint sizeToFit];
    [hint setFrameOrigin:NSMakePoint(NSMaxX(showHUD.frame)+6,round(NSMidY(showHUD.frame)-NSHeight(hint.frame)/2))];
    [hudPage addSubview:hint];
    NSTextField *backgroundLabel=[NSTextField labelWithString:@"HUD background"];
    backgroundLabel.frame=NSMakeRect(16,126,140,22);
    [hudPage addSubview:backgroundLabel];
    backgroundChoice=[[NSPopUpButton alloc] initWithFrame:NSMakeRect(178,125,101,24) pullsDown:NO];

    [backgroundChoice addItemsWithTitles:@[@"None",@"Black",@"White"]];
    [backgroundChoice selectItemAtIndex:2];
    [hudPage addSubview:backgroundChoice];
    NSTextField *caption=[NSTextField labelWithString:@"FOV text color"];
    caption.frame=NSMakeRect(16,96,140,22);
    [hudPage addSubview:caption];
    textChoice=[[NSPopUpButton alloc] initWithFrame:NSOffsetRect(backgroundChoice.frame,0,-30) pullsDown:NO];

    [textChoice addItemsWithTitles:@[@"Red",@"Green",@"Blue",@"Cyan",@"Magenta",@"Yellow"]];
    [textChoice selectItemAtIndex:2];
    for(NSPopUpButton *choice in @[backgroundChoice,textChoice]) {
        choice.controlSize=NSControlSizeRegular;
        choice.font=[NSFont systemFontOfSize:NSFont.systemFontSize];
        choice.bezelStyle=NSBezelStyleRounded;
    }
    [backgroundChoice setAccessibilityLabel:backgroundLabel.stringValue];
    [textChoice setAccessibilityLabel:caption.stringValue];
    backgroundChoice.target=self;
    backgroundChoice.action=@selector(updateMenuAppearance:);
    [self updateMenuAppearance:nil];
    [hudPage addSubview:textChoice];
    presetName=[NSTextField labelWithString:@""];
    presetName.frame=NSMakeRect(16,193,180,22);
    [settingsPage addSubview:presetName];
    auto reset=[NSButton buttonWithTitle:@"Reset to Fabric" target:self action:@selector(resetFabric:)];
    reset.frame=NSMakeRect(293,190,132,30);
    [settingsPage addSubview:reset];
    NSArray *names=@[@"Fade start",@"Fade end",@"Grid half-width",@"Cell spacing"];
    // Slider ranges are shortcuts. Only Apply validates the typed values.
    double low[]={0,1,1,.125}, high[]={64,512,512,8};
    float defaults[]={settings.start,settings.end,settings.edge,settings.spacing};
    for(int i=0;i<4;i++){
        CGFloat y=156-31*i;
        auto title=[NSTextField labelWithString:names[i]];
        title.frame=NSMakeRect(16,y,158,22);
        [settingsPage addSubview:title];
        fields[i]=[NSTextField textFieldWithString:[NSString stringWithFormat:@"%g",defaults[i]]];
        fields[i].frame=NSMakeRect(320,y,105,23);
        fields[i].tag=i;
        fields[i].delegate=self;
        auto slider=[NSSlider sliderWithValue:defaults[i] minValue:low[i] maxValue:high[i]
                                     target:self action:@selector(gridSlider:)];
        slider.tag=i;
        slider.frame=NSMakeRect(176,y,136,23);
        [slider setAccessibilityLabel:names[i]];
        sliders[i]=slider;
        [settingsPage addSubview:slider];
        [fields[i] setAccessibilityLabel:names[i]];
        [settingsPage addSubview:fields[i]];
    }
    feedback=[NSTextField labelWithString:@""];
    feedback.frame=NSMakeRect(16,7,300,42);
    feedback.maximumNumberOfLines=2;
    feedback.lineBreakMode=NSLineBreakByWordWrapping;
    [settingsPage addSubview:feedback];
    auto apply=[NSButton buttonWithTitle:@"Apply" target:self action:@selector(applyGrid:)];
    apply.frame=NSMakeRect(337,14,88,30);
    [settingsPage addSubview:apply];
    [self refreshPreset];
    quitButton.frame=NSMakeRect(176,12,88,30);
    [pausePanel.contentView addSubview:quitButton];
    pausePanel.hidden=YES;
    [view addSubview:pausePanel];
    view.delegate=self;
}
- (void)mtkView:(MTKView*)v drawableSizeWillChange:(CGSize)s {}
- (void)drawInMTKView:(MTKView*)view {
    auto now=std::chrono::steady_clock::now();
    float dt=std::chrono::duration<float>(now-last).count();
    [self advanceHUD:dt];
    if(!paused) camera.move(std::min(.05f,dt));
    last=now;
    auto pass=view.currentRenderPassDescriptor;
    if(!pass) return;
    auto cmd=[queue commandBuffer];
    auto encoder=[cmd renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:pipeline];
    auto size=view.drawableSize;
    V f=camera.forward(), r=camera.right();
    V offset,phase;
    PointLayout layout(settings);
    float step=settings.spacing*(pointMode ? layout.stride : 1);
    gridOrigin(camera.position,step,offset,phase);
    V frame[]={offset,r,simd_cross(r,f),f,
               {float(size.height/size.width),camera.projection(),step},phase,{pointMode ? float(layout.side) : 0.f,0,0}};
    simd_float2 fade={settings.start,settings.end};
    [encoder setFragmentBytes:&fade length:sizeof(fade) atIndex:0];
    [encoder setVertexBuffer:lines offset:0 atIndex:0];
    [encoder setVertexBytes:frame length:sizeof(frame) atIndex:1];
    if(pointMode)
        [encoder drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:layout.count()];
    else
        [encoder drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:count];
    if(hudOpacity>0) {
        [encoder setBlendColorRed:0 green:0 blue:0 alpha:hudOpacity];
        uint32_t solid=uint32_t(backgroundChoice.indexOfSelectedItem);
        uint32_t color=uint32_t(textChoice.indexOfSelectedItem);
        [encoder setFragmentBytes:&color length:sizeof(color) atIndex:1];
        [encoder setFragmentBytes:&solid length:sizeof(solid) atIndex:0];
        label.update(view.device,camera.fov,view.window.backingScaleFactor ?: 1);
        simd_float2 viewport={float(size.width),float(size.height)};
        [encoder setRenderPipelineState:hud];
        [encoder setVertexBuffer:label.dots offset:0 atIndex:0];
        [encoder setVertexBytes:&viewport length:sizeof(viewport) atIndex:1];
        [encoder drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:label.count];
        compass.update(view.device,camera.orientation,label.scale);
        [encoder setVertexBuffer:compass.dots offset:0 atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:compass.count];
    }
    [encoder endEncoding];
    // Only the smoke test copies the rendered pixels back to the CPU.
    id<MTLBuffer> readback=nil;
    auto texture=pass.colorAttachments[0].texture;
    NSUInteger stride=(texture.width*4+255)&~NSUInteger(255);
    if(smokeTest) {
        readback=[view.device newBufferWithLength:stride*texture.height options:MTLResourceStorageModeShared];
        auto blit=[cmd blitCommandEncoder];
        [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(texture.width,texture.height,1) toBuffer:readback
            destinationOffset:0 destinationBytesPerRow:stride destinationBytesPerImage:stride*texture.height];
        [blit endEncoding];
    }
    [cmd presentDrawable:view.currentDrawable];
    [cmd commit];
    if(smokeTest) {
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) { NSLog(@"%@",cmd.error); exit(2); }
        auto pixels=static_cast<const uint32_t*>(readback.contents);
        NSUInteger black=0,white=0,glyphs=0,axes=0;
        for(NSUInteger y=0;y<texture.height;y++)
            for(NSUInteger x=0;x<texture.width;x++) {
                uint32_t pixel=pixels[y*(stride/4)+x];
                black += pixel==0xff000000u;
                white += pixel==0xffffffffu;
                axes += pixel==0xffff0000u || pixel==0xff00ff00u || pixel==0xff0000ffu;
                glyphs += pixel==0xffffff00u || pixel==0xffff00ffu || pixel==0xff00ffffu;
            }
        NSUInteger other=texture.width*texture.height-black-white-glyphs-axes;
        NSLog(@"fov %.1f black %lu white %lu other %lu",camera.fov,black,white,other);
        if(other || !white || !black || (showHUD.state ? (!(axes || glyphs)) : (axes || glyphs))) exit(3);
        if(camera.targetFov<120.f) exit(0);
        camera.targetFov=camera.fov=60.f;
    }
}
@end

int main() {
    @autoreleasepool {
        smokeTest=getenv("FABRIC_TEST")!=nullptr;
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        NSRect rect=NSMakeRect(0,0,1000,700);
        World *window=[[World alloc] initWithContentRect:rect
            styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskResizable|NSWindowStyleMaskMiniaturizable
            backing:NSBackingStoreBuffered defer:NO];
        window.releasedWhenClosed=NO;
        window.title=@"Fabric";
        window.delegate=window;
        window.acceptsMouseMovedEvents=YES;
        MTKView *view=[[MTKView alloc] initWithFrame:rect device:MTLCreateSystemDefaultDevice()];
        window.contentView=view;
        [window setup:view];
        [window center];
        [window makeKeyAndOrderFront:nil];
        [NSApp activate];
        [NSApp run];
        [window capture:NO];
    }
}

