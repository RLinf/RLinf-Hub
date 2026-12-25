// Diagnostic only. Attach to the foreground app of the disposable AVD.
Java.perform(function () {
  const V = Java.use("android.view.View"), Run = Java.use("android.view.View$PerformClick");
  const pending = Java.use("java.util.IdentityHashMap").$new();
  const views = Java.use("java.util.IdentityHashMap").$new();
  const Str = Java.use("java.lang.String");
  let active = null;
  function within(ctx, fn) {
    const previous = active;
    active = ctx;
    try { return fn(); } finally { active = previous; }
  }
  V.onTouchEvent.implementation = function(e) {
    if (e.getActionMasked() !== 1) return this.onTouchEvent(e);
    const pos = Java.array("int", [0,0]);
    this.getLocationOnScreen(pos);
    const ctx = {id:"0x"+(e.getId()>>>0).toString(16),ms:Number(e.getEventTime()),
      x:e.getRawX(),y:e.getRawY(),role:this.getClass().getName().toString(),
      bounds:[pos[0],pos[1],pos[0]+this.getWidth(),pos[1]+this.getHeight()]};
    views.put(this, Str.$new(ctx.id));
    send({phase:"up",...ctx});
    return within(ctx,()=>this.onTouchEvent(e));
  };
  V.post.implementation = function(r) {
    if (!active || !Run.class.isInstance(r) || String(views.get(this)) !== active.id) return this.post(r);
    const ok = this.post(r);
    if (ok) {
      const ctx = pending.containsKey(r) ? null : active;
      pending.put(r, Str.$new(JSON.stringify(ctx)));
      send({phase:"post",ctx});
    }
    return ok;
  };
  Run.run.implementation = function() {
    const saved = pending.remove(this);
    return within(saved ? JSON.parse(saved.toString()) : null,()=>this.run());
  };
  V.performClick.implementation = function() {
    const sameView = active !== null && String(views.get(this)) === active.id;
    const result = this.performClick();
    send({phase:"performClick",ctx:active,sameView,listenerReturned:result,
      role:this.getClass().getName().toString()});
    return result;
  };
  send({phase:"ready"});
});
