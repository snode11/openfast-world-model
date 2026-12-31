! SPDX-License-Identifier: Apache-2.0
! Coupled rotor and modal blade equations of the physics world model.
!
! Blade equations are written in root axes: x downwind (flap), y edgewise, z to the tip. With the
! shaft direction a(beta) in these axes, locked yaw gives w = Omega*a - beta'*z. All inertia
! terms follow from one kinetic energy, so the rotor and the blades act on each other in pairs:
!
!   blade  q'' + (C + 2 S:[w]) q' + (K + S:X + Omega**2 cos(cone)**2 Kt + gz Kw) q = F + P'g - Z'X z
!   rotor  Jr Omega' + (moment of the blade motion relative to a rigid blade) = sum(Q + Qgravity) - Ts
!   shaft  theta' = Omega - omega_g/N, Ts = Ks theta + Cs theta', Jg omega_g' = Ts/N - Tg
!
! where [w] is the cross-product matrix, X = [w'] + [w]**2, and S, Z, P are inertia integrals of the
! mode shapes. The power is P = eta Tg omega_g. Only blade 1 carries the stiffness change h. Angles
! are in radians and all other quantities in SI units with mass-normalized modes.
!
! Free yaw adds y' times the vertical direction to w and transports the hub about the tower.
! yaw_terms adds the resulting inertia forces to both equations and gives the vertical reaction.
! The vertical angular momentum changes by aerodynamic torque minus spring and damper torque.
! With computed loads, bending shortening also contributes Omega*A(q,beta).q' to the kinetic
! energy. Its paired inertial residuals and Jacobian enter blade_terms through shortening_terms.
! The modal forces F and the torque Q are inputs or, with an allocated air model, follow from the wind,
! the motion and the static torsion of the blades. Loads, torsion and accelerations then form one fixed
! point per midpoint. The section moments of the blades are only available with computed loads.
module FAST_Farm_WorldModel_Physics
   use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
   use FAST_Farm_WorldModel, only: wp
   use FAST_Farm_WorldModel_Aero, only: naero
   use FAST_Farm_WorldModel_Blade, only: shortening_terms, vertical_shortening, yaw_geometry
   use FAST_Farm_WorldModel_Wind, only: WindSection
   use FAST_Farm_WorldModel_Loads
   implicit none
   private
   integer, parameter :: most = 80  ! iterations of the load balance and of its derivatives
   integer, parameter :: extra_iterations = 3  ! after convergence for sample tangents and load adjoints
   ! Blade modes in order: flap 1, edge 1, flap 2, flap 3, edge 2.
   public :: nmode, nblade, nstation, AirModel, AirLoads
   integer, parameter, public :: out_displacement = 1, out_velocity = 2, out_azimuth = 3, out_speed = 4, out_power = 5
   integer, parameter, public :: out_twist = 6, out_gen_speed = 7, out_moment = 8
   integer, parameter, public :: out_physical_moment = 9, out_yaw = 10, out_yaw_rate = 11
   public :: RotorModel, RotorState, RotorInput, between, scatter, advance_interval, reverse_interval
   public :: static_start, reverse_start, observe_rotor, reverse_observe, sample_loads, reverse_sample
   real(wp), parameter :: pi = acos(-1._wp), rpm = pi/30, degree = pi/180
   real(wp), parameter :: zhat(3) = [0._wp,0._wp,1._wp]
   ! Columns of the Jacobian of one blade: q, q', q'', then these scalars.
   integer, parameter :: jq = 0, jp = nmode, ja = 2*nmode
   integer, parameter :: jpsi = 3*nmode+1, jomega = jpsi+1, jaccel = jpsi+2, jpitch = jpsi+3, jrate = jpsi+4, jh = jpsi+5
   integer, parameter :: nr = nmode+1, ncol = jh, ny = nmode*nblade+1

   integer, parameter :: jr = jh+1, jdr = jr+1, nz = ny+1

   type RotorModel
      logical :: yaw_free = .false.
      real(wp) :: nacelle=0, hub_mass=0, overhang=0, yaw_spring=0, yaw_damping=0, yaw_gain=0, yaw_start=0
      real(wp) :: mass_moments(3)=0
      real(wp) :: dt, hmin, hmax, gear, efficiency, rotor_inertia, tilt, cone, gravity, psi0, omega0
      real(wp) :: generator_inertia, shaft_stiffness, shaft_damping
      integer :: substeps = 1
      ! Structure, its change with h, and the stiffening by centrifugal tension and by blade weight.
      real(wp), dimension(nmode,nmode) :: k0, kz, c0, cz, kt, kw
      ! Inertia integrals: S(k,l,i,j) of shape i along k and shape j along l, Z weighted with the
      ! radius, and P.
      real(wp) :: pair(3,3,nmode,nmode), arm(3,nmode), part(3,nmode)
      ! Allocated when the model computes its own aerodynamic loads from a wind section.
      type(AirModel), allocatable :: air
      ! Prescribed rotors read psi and Omega from the inputs instead of integrating them.
      logical :: prescribed = .false.
      ! Some output is a section moment, which needs the loads at the samples.
      logical :: moments = .false.
      integer :: ny = 0
      character(48), allocatable :: output_name(:)
      real(wp), allocatable :: output_scale(:), weight(:,:)
      integer, allocatable :: kind(:), blade(:)
   end type

   ! State, state direction or state cotangent. v is the blade velocity relative to axes that turn
   ! with the rotor but not with the pitch, along the root axes. It stays continuous when the pitch
   ! rate jumps, unlike q'.
   type RotorState
      real(wp) :: yaw=0, rate_y=0, cmd=0
      real(wp) :: psi = 0, omega = 0, twist = 0, gen_speed = 0, q(nmode,nblade) = 0, v(nmode,nblade) = 0
   end type

   ! Inputs at one instant, their direction or their cotangent. The rates are those of the driver
   ! interval that holds the instant, at a sample those of the interval that ends there.
   ! With computed loads, force and torque are not read. time selects the wind and has no derivative.
   type RotorInput
      real(wp) :: pitch(nblade) = 0, generator = 0, torque(nblade) = 0, force(nmode,nblade) = 0
      real(wp) :: psi = 0, omega = 0
      real(wp) :: pitch_rate(nblade) = 0, accel = 0, time = 0
   end type

   ! The equations at a solved motion, which the tangent and the adjoint reuse.
   type Solved
      type(RotorMotion) :: at
      real(wp) :: first(nmode,nblade) = 0  ! q' at the start of the step
      real(wp) :: shaft(3,4) = 0, jac(nr+1,jdr,nblade) = 0, left(nz,nz) = 0
      ! Bearing is the derivative of the resisting torque in yaw after eliminating the command.
      real(wp) :: gain=0, inertia=0, coupling=0, bearing=0
      type(AirLoads) :: air
      type(AirLinearization), allocatable :: lin  ! of the computed loads
   end type

   ! Start of the iteration, taken from the step before in the same interval. An interval starts from
   ! zero, so its result depends on its start state and inputs only.
   type Guess
      real(wp) :: acc_y=0
      real(wp) :: a(nmode,nblade) = 0, accel = 0, angle(nstation,nblade) = 0
   end type
contains
   ! Inputs at a share of the interval from a to b. Values vary linearly, so the rates are constant.
   type(RotorInput) function between(a, b, share, dt) result(u)
      type(RotorInput), intent(in) :: a, b
      real(wp), intent(in) :: share, dt
      u%pitch = (1-share)*a%pitch+share*b%pitch
      u%generator = (1-share)*a%generator+share*b%generator
      u%torque = (1-share)*a%torque+share*b%torque
      u%force = (1-share)*a%force+share*b%force
      u%psi = (1-share)*a%psi+share*b%psi
      u%omega = (1-share)*a%omega+share*b%omega
      u%time = (1-share)*a%time+share*b%time
      u%pitch_rate = (b%pitch-a%pitch)/dt
      u%accel = (b%omega-a%omega)/dt
   end function

   ! Transpose of between.
   subroutine scatter(ubar, share, dt, abar, bbar)
      type(RotorInput), intent(in) :: ubar
      real(wp), intent(in) :: share, dt
      type(RotorInput), intent(inout) :: abar, bbar
      call add(abar, 1-share, -1/dt)
      call add(bbar, share, 1/dt)
   contains
      subroutine add(x, part, rate)
         type(RotorInput), intent(inout) :: x
         real(wp), intent(in) :: part, rate
         x%pitch = x%pitch+part*ubar%pitch+rate*ubar%pitch_rate
         x%generator = x%generator+part*ubar%generator
         x%torque = x%torque+part*ubar%torque
         x%force = x%force+part*ubar%force
         x%psi = x%psi+part*ubar%psi
         x%omega = x%omega+part*ubar%omega+rate*ubar%accel
      end subroutine
   end subroutine

   pure function skew(w) result(a)
      real(wp), intent(in) :: w(3)
      real(wp) :: a(3,3)
      a(:,1) = [0._wp,w(3),-w(2)]
      a(:,2) = [-w(3),0._wp,w(1)]
      a(:,3) = [w(2),-w(1),0._wp]
   end function

   ! Modal matrix of phi_i . (a phi_j), integrated over the blade mass.
   pure function modal(m, a) result(b)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: a(3,3)
      real(wp) :: b(nmode,nmode)
      integer :: k, l
      b = 0
      do l=1,3
         do k=1,3
            if (a(k,l)/=0) b = b+a(k,l)*m%pair(k,l,:,:)
         end do
      end do
   end function

   ! Turn by the pitch. Positive pitch turns the root axes about -z.
   pure function pitched(beta, x) result(y)
      real(wp), intent(in) :: beta, x(3)
      real(wp) :: y(3)
      y = [cos(beta)*x(1)-sin(beta)*x(2), sin(beta)*x(1)+cos(beta)*x(2), x(3)]
   end function

   ! z cross x, which is the derivative of pitched() with respect to the pitch.
   pure function quarter(x) result(y)
      real(wp), intent(in) :: x(3)
      real(wp) :: y(3)
      y = [-x(2), x(1), 0._wp]
   end function

   ! Gravity in root axes, R(beta) R_cone R(psi) R_tilt [0,0,-g], and its first two derivatives in psi.
   subroutine gravity_axes(m, psi, beta, g, dg, ddg)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: psi, beta
      real(wp), intent(out) :: g(3), dg(3), ddg(3)
      real(wp) :: still(3), along(3), across(3)
      still = sin(m%tilt)*[cos(m%cone), 0._wp, sin(m%cone)]
      along = cos(m%tilt)*[-sin(m%cone), 0._wp, cos(m%cone)]
      across = cos(m%tilt)*[0._wp, 1._wp, 0._wp]
      g = -m%gravity*pitched(beta, still+cos(psi)*along+sin(psi)*across)
      dg = -m%gravity*pitched(beta, cos(psi)*across-sin(psi)*along)
      ddg = m%gravity*pitched(beta, cos(psi)*along+sin(psi)*across)
   end subroutine

   ! Gaussian elimination with partial pivoting for the small systems.
   function solve(matrix, rhs) result(x)
      real(wp), intent(in) :: matrix(:,:), rhs(:)
      real(wp) :: x(size(rhs)), a(size(rhs),size(rhs)+1), row(size(rhs)+1)
      integer :: i, k, p, n
      n = size(rhs)
      a(:,:n) = matrix
      a(:,n+1) = rhs
      do k=1,n
         p = k-1+maxloc(abs(a(k:,k)),1)
         row = a(p,:)
         a(p,:) = a(k,:)
         a(k,:) = row
         do i=k+1,n
            if (a(i,k)/=0) a(i,k:) = a(i,k:)-a(i,k)/a(k,k)*a(k,k:)
         end do
      end do
      do k=n,1,-1
         x(k) = (a(k,n+1)-dot_product(a(k,k+1:n),x(k+1:)))/a(k,k)
      end do
   end function

   real(wp) function blade_change(b, h)
      integer, intent(in) :: b
      real(wp), intent(in) :: h
      blade_change = merge(h, 0._wp, b==1)
   end function

   ! Residual r of blade b and its Jacobian. Rows 1:nmode are the modal equations. Row nmode+1 is the
   ! shaft moment that the blade motion adds to Jr Omega'. p and acc are q' and q''. The prescribed
   ! load and torque enter with coefficient -1 and are left to the caller.
   subroutine blade_terms(m, b, h, psi, omega, accel, beta, rate, q, p, acc, r, jac)
      type(RotorModel), intent(in) :: m
      integer, intent(in) :: b
      real(wp), intent(in) :: h, psi, omega, accel, beta, rate, q(nmode), p(nmode), acc(nmode)
      real(wp), intent(out) :: r(nr), jac(nr,ncol)
      real(wp), dimension(3) :: a, a1, a2, g, dg, ddg, pull
      real(wp), dimension(3,3) :: w, x, y
      real(wp), dimension(nmode,nmode) :: k, c, kin, gyro, lever
      real(wp), dimension(nmode) :: kt_q, kt_p, kw_q
      real(wp) :: flat, change, extra(nr), partial(nr,3*nmode+4)
      a = pitched(beta, [cos(m%cone), 0._wp, sin(m%cone)])
      a1 = quarter(a)
      a2 = quarter(a1)
      flat = cos(m%cone)**2
      change = blade_change(b,h)
      call gravity_axes(m, psi+2*pi*(b-1)/nblade, beta, g, dg, ddg)
      w = skew(omega*a-rate*zhat)
      x = skew(accel*a+omega*rate*a1)+matmul(w,w)
      y = skew(a)
      k = m%k0+change*m%kz+modal(m,x)+omega**2*flat*m%kt+g(3)*m%kw
      c = m%c0+change*m%cz+2*modal(m,w)
      kin = modal(m, matmul(transpose(y),x))
      gyro = modal(m, 2*matmul(transpose(y),w))
      lever = modal(m, transpose(y))
      kt_q = matmul(m%kt,q)
      kt_p = matmul(m%kt,p)
      kw_q = matmul(m%kw,q)
      pull = matmul(m%part,q)

      r(:nmode) = acc+matmul(c,p)+matmul(k,q)+matmul(x(:,3),m%arm)-matmul(g,m%part)
      jac = 0
      jac(:nmode,jq+1:jq+nmode) = k
      jac(:nmode,jp+1:jp+nmode) = c
      jac(:nmode,ja+1:ja+nmode) = identity()
      call moment(matmul(transpose(y),x), 2*matmul(transpose(y),w), transpose(y), r(nr))
      r(nr) = r(nr)-flat*(accel*dot_product(q,kt_q)+2*omega*dot_product(p,kt_q)) &
            - dot_product(dg,pull)+dg(3)/2*dot_product(q,kw_q)
      jac(nr,jq+1:jq+nmode) = edge(matmul(transpose(y),x))+matmul(kin+transpose(kin),q)+matmul(gyro,p) &
         + matmul(lever,acc)-2*flat*(accel*kt_q+omega*kt_p)-matmul(dg,m%part)+dg(3)*kw_q
      jac(nr,jp+1:jp+nmode) = matmul(2*matmul(y(:,3),w),m%arm)+matmul(q,gyro)-2*flat*omega*kt_q
      jac(nr,ja+1:ja+nmode) = matmul(y(:,3),m%arm)+matmul(q,lever)

      jac(:nmode,jpsi) = dg(3)*kw_q-matmul(dg,m%part)
      jac(nr,jpsi) = ddg(3)/2*dot_product(q,kw_q)-dot_product(ddg,pull)
      call along(jomega, a, rate*a1, 0*a)
      jac(:nmode,jomega) = jac(:nmode,jomega)+2*omega*flat*kt_q
      jac(nr,jomega) = jac(nr,jomega)-2*flat*dot_product(p,kt_q)
      call along(jaccel, 0*a, a, 0*a)
      jac(nr,jaccel) = jac(nr,jaccel)-flat*dot_product(q,kt_q)
      call along(jpitch, omega*a1, accel*a1+omega*rate*a2, a1)
      jac(:nmode,jpitch) = jac(:nmode,jpitch)-matmul(quarter(g),m%part)
      jac(nr,jpitch) = jac(nr,jpitch)-dot_product(quarter(dg),pull)
      call along(jrate, -zhat, omega*a1, 0*a)
      jac(:nmode,jh) = blade_change(b,1._wp)*(matmul(m%cz,p)+matmul(m%kz,q))
      if (allocated(m%air)) then
         call shortening_terms(m%air%blade,q,p,acc,omega,accel,beta,rate,extra,partial)
         r = r+extra
         jac(:,:jpsi-1) = jac(:,:jpsi-1)+partial(:,:3*nmode)
         jac(:,jomega:jrate) = jac(:,jomega:jrate)+partial(:,3*nmode+1:)
      end if
   contains
      ! Shaft moment of the inertia forces for given products with the lever matrix.
      subroutine moment(yx, yw, yt, value)
         real(wp), intent(in) :: yx(3,3), yw(3,3), yt(3,3)
         real(wp), intent(out) :: value
         value = dot_product(edge(yx),q)+dot_product(q,matmul(modal(m,yx),q)) &
               + dot_product(matmul(yw(3,:),m%arm),p)+dot_product(q,matmul(modal(m,yw),p)) &
               + dot_product(matmul(yt(3,:),m%arm),acc)+dot_product(q,matmul(modal(m,yt),acc))
      end subroutine

      pure function edge(yx) result(e)
         real(wp), intent(in) :: yx(3,3)
         real(wp) :: e(nmode)
         e = matmul(yx(3,:)+yx(:,3),m%arm)
      end function

      ! Derivative along a scalar that changes w, w' and the shaft direction by dw, dt and da.
      subroutine along(col, dw, dt, da)
         integer, intent(in) :: col
         real(wp), intent(in) :: dw(3), dt(3), da(3)
         real(wp), dimension(3,3) :: ww, xx, yy
         ww = skew(dw)
         xx = skew(dt)+matmul(ww,w)+matmul(w,ww)
         yy = transpose(skew(da))
         jac(:nmode,col) = 2*matmul(modal(m,ww),p)+matmul(modal(m,xx),q)+matmul(xx(:,3),m%arm)
         call moment(matmul(yy,x)+matmul(transpose(y),xx), 2*(matmul(yy,w)+matmul(transpose(y),ww)), yy, jac(nr,col))
      end subroutine
   end subroutine

   ! Per blade, extra modal and shaft residuals and the full vertical moment of inertia forces.
   ! The mass blocks alone precondition the nonlinear iteration. At the solution, differentiate
   ! the entire residual, including the varying frame and shortening, for both linear solves.
   subroutine yaw_terms(m,s,k,res,jac,linearize)
      type(RotorModel), intent(in) :: m
      type(RotorMotion), intent(in) :: s
      integer, intent(in) :: k
      real(wp), intent(inout) :: res(nr+1),jac(nr+1,jdr)
      logical, intent(in) :: linearize
      real(wp) :: a(3),t(3),b(3),tp(3),bp(3),w(3),hub(3),pos(3),vel(3),asum(3)
      real(wp) :: ax(3,3),tx(3,3),wx(3,3),xx(3,3),delta(3,3),rr(3,3),ru(3,3),ra(3,3)
      real(wp) :: b0,d0,bpsi,dpsi,qt,qw,atp,btp,ct,cp,dt,dp
      real(wp) :: kt(nmode),kw(nmode),a0(nmode),ap(nmode),ab(nmode),j(nmode,nmode),tmp(nmode,nmode)
      real(wp) :: bq(nmode),dq0(nmode),adot(nmode),seed(jdr)
      integer :: i,l
      associate(q=>s%q(:,k),u=>s%p(:,k),du=>s%a(:,k),om=>s%omega,r=>s%rate_y,dr=>s%acc_y, &
                rate=>s%pitch_rate(k),beta=>s%pitch(k),mass=>m%mass_moments)
         call yaw_geometry(m%air%blade,s%psi+2*pi*(k-1)/nblade,beta,t,b)
         a = pitched(beta,[cos(m%cone),0._wp,sin(m%cone)])
         ax = skew(a)
         tx = skew(t)
         tp = -matmul(ax,t)
         bp = -matmul(ax,b)
         w = om*a-rate*zhat
         wx = skew(w+r*t)
         delta = skew(dr*t+r*matmul(tx,w))+r*(matmul(tx,skew(w))+matmul(wx,tx))
         xx = skew(s%accel*a+om*rate*quarter(a))+matmul(skew(w),skew(w))+delta
         hub = dr*b+r*r*matmul(tx,b)
         pos = mass(2)*zhat+matmul(m%part,q)
         vel = matmul(m%part,u)
         asum = mass(1)*hub+matmul(xx,pos)+2*matmul(wx,vel)+matmul(m%part,du)
         ! Mass integrals of position times position, relative velocity and relative acceleration.
         rr = 0
         ru = 0
         ra = 0
         do i=1,nmode
            do l=1,nmode
               rr = rr+m%pair(:,:,i,l)*(q(i)*q(l))
               ru = ru+m%pair(:,:,i,l)*(q(i)*u(l))
               ra = ra+m%pair(:,:,i,l)*(q(i)*du(l))
            end do
         end do
         rr(3,3) = rr(3,3)+mass(3)
         rr(3,:) = rr(3,:)+matmul(m%arm,q)
         rr(:,3) = rr(:,3)+matmul(m%arm,q)
         ru(3,:) = ru(3,:)+matmul(m%arm,u)
         ra(3,:) = ra(3,:)+matmul(m%arm,du)

         ! Shortening energy r*(Omega*B0 + A0.u) + r**2*D0/2, with psi and q partials.
         kt = matmul(m%kt,q)
         kw = matmul(m%kw,q)
         qt = dot_product(q,kt)
         qw = dot_product(q,kw)
         atp = dot_product(a(:2),t(:2))
         btp = dot_product(a(:2),tp(:2))
         ct = dot_product(b,ax(:,3))
         cp = dot_product(bp,ax(:,3))
         dt = dot_product(b,tx(:,3))
         dp = dot_product(bp,tx(:,3))-dot_product(b,quarter(tp))
         b0 = -atp*qt-ct*qw/2
         d0 = -sum(t(:2)**2)*qt-dt*qw
         bpsi = -btp*qt-cp*qw/2
         dpsi = -2*dot_product(t(:2),tp(:2))*qt-dp*qw
         bq = -2*atp*kt-ct*kw
         dq0 = -2*(sum(t(:2)**2)*kt+dt*kw)
         call vertical_shortening(m%air%blade,q,t,a0,j)
         call vertical_shortening(m%air%blade,q,tp,ap,tmp)
         call vertical_shortening(m%air%blade,q,quarter(t),ab,tmp)
         a0 = a0-b(3)*kw
         ap = ap-bp(3)*kw
         j = j-b(3)*m%kw
         adot = matmul(j,u)+om*ap+rate*ab
         res(:nmode) = res(:nmode)+matmul(delta(:,3),m%arm)+matmul(hub,m%part)+matmul(modal(m,delta),q) &
                     +2*r*matmul(modal(m,tx),u)+dr*a0+r*(adot-matmul(transpose(j),u)-om*bq)-r*r*dq0/2
         res(nr) = res(nr)+dot_product(matmul(ax,pos),hub)+sum(matmul(transpose(ax),delta)*rr) &
                 +2*r*sum(matmul(transpose(ax),tx)*ru)+dr*b0+r*dot_product(bq-ap,u)-r*r*dpsi/2
         res(nr+1) = dot_product(b,asum)+dot_product(matmul(tx,pos),hub)+sum(matmul(transpose(tx),xx)*rr) &
                    +2*sum(matmul(transpose(tx),wx)*ru)+sum(transpose(tx)*ra) &
                    +s%accel*b0+om*(dot_product(bq,u)+om*bpsi)+dot_product(a0,du)+dot_product(adot,u) &
                    +dr*d0+r*(dot_product(dq0,u)+om*dpsi)
         jac(:nmode,jdr) = matmul(b,m%part)+matmul(tx(:,3),m%arm)+matmul(modal(m,tx),q)+a0
         jac(nr,jdr) = dot_product(matmul(ax,pos),b)+sum(matmul(transpose(ax),tx)*rr)+b0
         jac(nr+1,ja+1:ja+nmode) = jac(:nmode,jdr)
         jac(nr+1,jaccel) = jac(nr,jdr)
         jac(nr+1,jdr) = mass(1)*sum(b*b)+2*dot_product(matmul(tx,pos),b)+sum(matmul(transpose(tx),tx)*rr)+d0
         if (.not.linearize) return
         do i=1,jr
            if ((i>ja.and.i<jpsi).or.i==jaccel.or.i==jh) cycle
            seed = 0
            seed(i) = 1
            call along(q,u,du,om,rate,r,dr,seed,jac(:,i))
         end do
      end associate
   contains
      ! The acceleration columns are the symmetric mass blocks above.
      subroutine along(q,u,du,om,rate,r,dr,v,col)
         real(wp), intent(in) :: q(nmode),u(nmode),du(nmode),om,rate,r,dr,v(jdr)
         real(wp), intent(inout) :: col(nr+1)
         real(wp) :: da(3),dtv(3),db(3),dtp(3),dbp(3),dw(3),dhub(3),dpos(3),dvel(3),dasum(3)
         real(wp) :: dax(3,3),dtx(3,3),dwx(3,3),dxx(3,3),ddelta(3,3),drr(3,3),dru(3,3),dra(3,3)
         real(wp) :: dkt(nmode),dkw(nmode),da0(nmode),dap(nmode),dab(nmode),dadot(nmode),dbq(nmode),ddq(nmode)
         real(wp) :: dj(nmode,nmode),work(nmode,nmode),unused(nmode),db0,dd0,dbpsi,ddpsi,dqt,dqw
         real(wp) :: datp,dbtp,dct,dcp,ddt,ddp,tt,dt2
         integer :: h,l
         associate(dq=>v(1:nmode),dv=>v(jp+1:jp+nmode),dom=>v(jomega),dbeta=>v(jpitch), &
                   dpsi0=>v(jpsi),dpitch=>v(jrate),dy=>v(jr))
            da = dbeta*quarter(a)
            dtv = dbeta*quarter(t)+dpsi0*tp
            db = dbeta*quarter(b)+dpsi0*bp
            dax = skew(da)
            dtx = skew(dtv)
            dtp = -matmul(dax,t)-matmul(ax,dtv)
            dbp = -matmul(dax,b)-matmul(ax,db)
            dw = dom*a+om*da-dpitch*zhat
            dwx = skew(dw+dy*t+r*dtv)
            ddelta = skew(dr*dtv+dy*matmul(tx,w)+r*(matmul(dtx,w)+matmul(tx,dw))) &
                   +dy*(matmul(tx,skew(w))+matmul(wx,tx)) &
                   +r*(matmul(dtx,skew(w))+matmul(tx,skew(dw))+matmul(dwx,tx)+matmul(wx,dtx))
            dxx = skew(s%accel*da+(dom*rate+om*dpitch)*quarter(a)+om*rate*quarter(da)) &
                +matmul(skew(dw),skew(w))+matmul(skew(w),skew(dw))+ddelta
            dhub = dr*db+2*r*dy*matmul(tx,b)+r*r*(matmul(dtx,b)+matmul(tx,db))
            dpos = matmul(m%part,dq)
            dvel = matmul(m%part,dv)
            dasum = m%mass_moments(1)*dhub+matmul(dxx,pos)+matmul(xx,dpos)+2*(matmul(dwx,vel)+matmul(wx,dvel))
            drr = 0
            dru = 0
            dra = 0
            do h=1,nmode
               do l=1,nmode
                  drr = drr+m%pair(:,:,h,l)*(dq(h)*q(l)+q(h)*dq(l))
                  dru = dru+m%pair(:,:,h,l)*(dq(h)*u(l)+q(h)*dv(l))
                  dra = dra+m%pair(:,:,h,l)*dq(h)*du(l)
               end do
            end do
            drr(3,:) = drr(3,:)+matmul(m%arm,dq)
            drr(:,3) = drr(:,3)+matmul(m%arm,dq)
            dru(3,:) = dru(3,:)+matmul(m%arm,dv)
            dkt = matmul(m%kt,dq)
            dkw = matmul(m%kw,dq)
            dqt = 2*dot_product(kt,dq)
            dqw = 2*dot_product(kw,dq)
            datp = sum(da(:2)*t(:2)+a(:2)*dtv(:2))
            dbtp = sum(da(:2)*tp(:2)+a(:2)*dtp(:2))
            dct = sum(db*ax(:,3)+b*dax(:,3))
            dcp = sum(dbp*ax(:,3)+bp*dax(:,3))
            ddt = sum(db*tx(:,3)+b*dtx(:,3))
            ddp = sum(dbp*tx(:,3)+bp*dtx(:,3)-db*quarter(tp)-b*quarter(dtp))
            tt = sum(t(:2)**2)
            dt2 = 2*sum(t(:2)*dtv(:2))
            db0 = -datp*qt-atp*dqt-(dct*qw+ct*dqw)/2
            dd0 = -dt2*qt-tt*dqt-ddt*qw-dt*dqw
            dbpsi = -dbtp*qt-btp*dqt-(dcp*qw+cp*dqw)/2
            ddpsi = -2*sum(dtv(:2)*tp(:2)+t(:2)*dtp(:2))*qt-2*sum(t(:2)*tp(:2))*dqt-ddp*qw-dp*dqw
            dbq = -2*(datp*kt+atp*dkt)-dct*kw-ct*dkw
            ddq = -2*(dt2*kt+tt*dkt+ddt*kw+dt*dkw)
            call vertical_shortening(m%air%blade,q,dtv,da0,dj)
            call vertical_shortening(m%air%blade,dq,t,unused,work)
            dj = dj+work-db(3)*m%kw
            da0 = da0+matmul(j,dq)-db(3)*kw
            call vertical_shortening(m%air%blade,q,dtp,dap,work)
            call vertical_shortening(m%air%blade,q,tp,unused,work)
            dap = dap+matmul(work,dq)-dbp(3)*kw-bp(3)*dkw
            call vertical_shortening(m%air%blade,q,quarter(dtv),dab,work)
            call vertical_shortening(m%air%blade,q,quarter(t),unused,work)
            dab = dab+matmul(work,dq)
            dadot = matmul(dj,u)+matmul(j,dv)+dom*ap+om*dap+dpitch*ab+rate*dab
            col(:nmode) = col(:nmode)+matmul(ddelta(:,3),m%arm)+matmul(dhub,m%part) &
               +matmul(modal(m,ddelta),q)+matmul(modal(m,delta),dq) &
               +2*(matmul(modal(m,dy*tx+r*dtx),u)+r*matmul(modal(m,tx),dv)) &
               +dr*da0+dy*(adot-matmul(transpose(j),u)-om*bq) &
               +r*(dadot-matmul(transpose(dj),u)-matmul(transpose(j),dv)-dom*bq-om*dbq)-r*dy*dq0-r*r*ddq/2
            col(nr) = col(nr)+sum((matmul(dax,pos)+matmul(ax,dpos))*hub+matmul(ax,pos)*dhub) &
               +contract(ax,delta,rr,dax,ddelta,drr)+2*dy*sum(matmul(transpose(ax),tx)*ru) &
               +2*r*contract(ax,tx,ru,dax,dtx,dru)+dr*db0+dy*sum((bq-ap)*u) &
               +r*sum((dbq-dap)*u+(bq-ap)*dv)-r*dy*dpsi-r*r*ddpsi/2
            col(nr+1) = sum(db*asum+b*dasum)+sum((matmul(dtx,pos)+matmul(tx,dpos))*hub+matmul(tx,pos)*dhub) &
               +contract(tx,xx,rr,dtx,dxx,drr)+2*contract(tx,wx,ru,dtx,dwx,dru)+sum(transpose(dtx)*ra+transpose(tx)*dra) &
               +s%accel*db0+dom*(sum(bq*u)+2*om*bpsi)+om*(sum(dbq*u+bq*dv)+om*dbpsi) &
               +sum(da0*du+dadot*u+adot*dv)+dr*dd0+dy*(sum(dq0*u)+om*dpsi) &
               +r*(sum(ddq*u+dq0*dv)+dom*dpsi+om*ddpsi)
         end associate
      end subroutine

      pure real(wp) function contract(x,y,z,dx,dy,dz)
         real(wp), dimension(3,3), intent(in) :: x,y,z,dx,dy,dz
         contract = sum((matmul(transpose(dx),y)+matmul(transpose(x),dy))*z+matmul(transpose(x),y)*dz)
      end function
   end subroutine

   ! Eliminate the linear shaft equations at the same midpoint as the blades. The columns are
   ! initial twist, initial generator speed, midpoint rotor speed and midpoint generator torque.
   ! Rows give shaft torque, twist rate and generator acceleration. For B = Cs + half*Ks,
   ! Ts = Ks*theta0 + B*(Omega_mid - (omega_g0 + half*(Ts/N - Tg)/Jg)/N).
   pure function shaft_map(m, half) result(a)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: half
      real(wp) :: a(3,4), b, ratio
      b = m%shaft_damping+half*m%shaft_stiffness
      ratio = half/(m%generator_inertia*m%gear)
      a(1,:) = [m%shaft_stiffness, -b/m%gear, b, b*ratio]/(1+b*ratio/m%gear)
      a(3,:) = a(1,:)/m%gear
      a(3,4) = a(3,4)-1
      a(3,:) = a(3,:)/m%generator_inertia
      a(2,:) = [0._wp, -1/m%gear, 1._wp, 0._wp]-half*a(3,:)/m%gear
   end function

   ! q' at the start of a step in axes that turn with the pitch, and its direction.
   function relative(m, u, x) result(p)
      type(RotorModel), intent(in) :: m
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      real(wp) :: p(nmode,nblade), z(nmode,nmode)
      integer :: b
      z = modal(m,skew(zhat))
      do b=1,nblade
         p(:,b) = x%v(:,b)+u%pitch_rate(b)*matmul(z,x%q(:,b))
      end do
   end function

   ! Motion half a step after x for given accelerations. With half = 0 it is the motion at x itself.
   ! For fixed model, step and active controller gain this map also applies to directions.
   type(RotorMotion) function moved(m, h, half, u, x, first, a, accel, acc_y, gain) result(s)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, half, first(nmode,nblade), a(nmode,nblade), accel, acc_y, gain
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      if (m%yaw_free) then
         s%acc_y = acc_y
         s%rate_y = x%rate_y+half*acc_y
         s%yaw = x%yaw+half*s%rate_y
         s%cmd_rate = -gain*s%yaw
      end if
      s%h = h
      s%pitch = u%pitch
      s%pitch_rate = u%pitch_rate
      s%a = a
      s%p = first+half*a
      s%q = x%q+half*s%p
      if (m%prescribed) then
         s%accel = u%accel
         s%omega = u%omega
         s%psi = u%psi
      else
         s%accel = accel
         s%omega = x%omega+half*accel
         s%psi = x%psi+half*s%omega
      end if
   end function

   ! Each blade contributes to both angular equations. For a prescribed rotor or locked yaw
   ! the corresponding acceleration has a unit row and column and zero right hand side.
   subroutine equations(m,half,u,x,e,res,linearize)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: half
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      type(Solved), intent(inout) :: e
      real(wp), intent(out) :: res(nz)
      logical, intent(in) :: linearize
      real(wp) :: r(nr+1),chain(nr+1,nmode),turn(nr+1),yaw(nr+1)
      integer :: b,i,j,rows(nr+1)
      e%left = 0
      e%jac = 0
      associate(s=>e%at)
         res(ny) = m%rotor_inertia*s%accel-sum(u%torque) &
                  +dot_product(e%shaft(1,:),[x%twist,x%gen_speed,s%omega,u%generator])+e%coupling*s%acc_y
         e%left(ny,ny) = m%rotor_inertia+half*e%shaft(1,3)
         res(nz) = 0
         e%left(nz,nz) = 1
         if (m%yaw_free) then
            res(nz) = e%inertia*s%acc_y+e%coupling*s%accel+m%yaw_spring*(s%yaw-(x%cmd+half*s%cmd_rate)) &
                     +m%yaw_damping*(s%rate_y-s%cmd_rate)-sum(e%air%vertical)
            e%left(ny,nz) = e%coupling
            e%left(nz,ny) = e%coupling
            e%left(nz,nz) = e%inertia+half*(m%yaw_damping+half*e%bearing)
         end if
         do b=1,nblade
            i = nmode*(b-1)
            rows = [(i+j,j=1,nmode),ny,nz]
            associate(jac=>e%jac(:,:,b))
               r(nr+1) = 0
               call blade_terms(m,b,s%h,s%psi,s%omega,s%accel,s%pitch(b),s%pitch_rate(b), &
                                s%q(:,b),s%p(:,b),s%a(:,b),r(:nr),jac(:nr,:ncol))
               if (m%yaw_free) call yaw_terms(m,s,b,r,jac,linearize)
               chain = half**2*jac(:,jq+1:jq+nmode)+half*jac(:,jp+1:jp+nmode)+jac(:,ja+1:ja+nmode)
               turn = jac(:,jaccel)+half*jac(:,jomega)+half**2*jac(:,jpsi)
               yaw = jac(:,jdr)+half*jac(:,jr)
            end associate
            res(i+1:i+nmode) = r(:nmode)-u%force(:,b)
            res(ny:nz) = res(ny:nz)+r(nr:)
            e%left(rows,i+1:i+nmode) = chain
            e%left(rows,ny) = e%left(rows,ny)+turn
            e%left(rows,nz) = e%left(rows,nz)+yaw
         end do
      end associate
      if (m%prescribed) then
         e%left(ny,:) = 0
         e%left(:,ny) = 0
         e%left(ny,ny) = 1
         res(ny) = 0
      end if
   end subroutine

   ! Accelerations that satisfy the equations half a step after x with the inputs u of that time.
   ! Computed loads and the static torsion they cause are iterated together with the accelerations.
   ! AeroDyn's choice between the two inflow branches jumps, so a midpoint at such a jump may have no
   ! solution. After `hold` iterations a node that has reached the lower branch therefore stays on it.
   subroutine balance_motion(m, h, half, u, x, start, e, message)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, half
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      type(Guess), intent(inout) :: start
      type(Solved), intent(out) :: e
      character(*), intent(out) :: message
      integer, parameter :: hold = 10
      type(RotorInput) :: given
      real(wp) :: res(nz), change(nz), turned, axial
      logical :: allowed(naero,nblade), used(naero,nblade)
      integer :: trial
      message = ''
      e%shaft = shaft_map(m,half)
      e%first = relative(m,u,x)
      if (m%yaw_free) then
         ! Only the part of the shaft inertia outside the translational blade integrals remains.
         axial = m%rotor_inertia-nblade*m%mass_moments(3)*cos(m%cone)**2
         e%inertia = m%nacelle+m%hub_mass*(m%overhang*cos(m%tilt))**2+axial*sin(m%tilt)**2
         e%coupling = axial*sin(m%tilt)
         e%gain = merge(m%yaw_gain,0._wp,u%time>=m%yaw_start)
         e%bearing = m%yaw_spring+e%gain*(m%yaw_damping+half*m%yaw_spring)
      end if
      given = u
      allowed = .true.
      turned = 0
      do trial=1,most
         e%at = moved(m, h, half, u, x, e%first, start%a, start%accel, start%acc_y, e%gain)
         if (allocated(m%air)) then
            call air_loads(m%air, u%time, half==0, e%at, start%angle, e%air, used, message, allowed)
            if (message/='') return
            if (trial>=hold) allowed = allowed .and. used
            given%force = e%air%modal
            given%torque = e%air%torque
            turned = maxval(abs(e%air%angle-start%angle))
            start%angle = e%air%angle
         end if
         call equations(m, half, given, x, e, res, .false.)
         change = -solve(e%left, res)
         start%a = start%a+reshape(change(:ny-1), [nmode,nblade])
         start%accel = start%accel+change(ny)
         start%acc_y = start%acc_y+change(nz)
         if (.not.all(ieee_is_finite(change))) exit
         if (turned<=1.e-12_wp .and. small(change)) then
            e%at = moved(m, h, half, u, x, e%first, start%a, start%accel, start%acc_y, e%gain)
            if (.not.allocated(m%air)) return
            if (m%yaw_free) call equations(m, half, given, x, e, res, .true.)
            allocate(e%lin)
            call air_loads(m%air, u%time, half==0, e%at, start%angle, e%air, used, message, allowed, e%lin)
            return
         end if
      end do
      message = 'equations of motion not converged'
   contains
      ! Check blade, rotor and yaw speeds separately at midpoints, accelerations at samples.
      logical function small(c)
         real(wp), intent(in) :: c(nz)
         if (half>0) then
            small = half*maxval(abs(c(:ny-1)))<=1.e-12_wp*(1+maxval(abs(e%at%p))) .and. &
                    half*abs(c(ny))<=1.e-12_wp*(1+abs(e%at%omega)) .and. &
                    half*abs(c(nz))<=1.e-12_wp*(1+abs(e%at%rate_y))
         else
            small = maxval(abs(c(:ny-1)))<=1.e-11_wp*(1+maxval(abs(e%at%a))) .and. &
                    abs(c(ny))<=1.e-11_wp*(1+abs(e%at%accel)) .and. &
                    abs(c(nz))<=1.e-11_wp*(1+abs(e%at%acc_y))
         end if
      end function
   end subroutine

   ! Directions of the solved motion and of its loads. The loads depend on the accelerations and on
   ! the section angle, so the linear system is solved by the same iteration as the motion itself.
   subroutine motion_direction(m, half, u, x, e, dh, du, dx, ds, dair, message)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: half, dh
      type(RotorInput), intent(in) :: u, du
      type(RotorState), intent(in) :: x, dx
      type(Solved), intent(in) :: e
      type(RotorMotion), intent(out) :: ds
      type(AirLoads), intent(out) :: dair
      character(*), intent(out) :: message
      type(AirLoads) :: last
      real(wp) :: dfirst(nmode,nblade), rhs(nz), y(nz), r(nr+1), z(nmode,nmode)
      real(wp) :: torque_scale, rotor_scale, yaw_scale, left(nz,nz)
      integer :: b, i, trial, stop_at
      message = ''
      z = modal(m,skew(zhat))
      do b=1,nblade
         dfirst(:,b) = dx%v(:,b)+matmul(z, du%pitch_rate(b)*x%q(:,b)+u%pitch_rate(b)*dx%q(:,b))
      end do
      ds = moved(m, dh, half, du, dx, dfirst, 0*dfirst, 0._wp, 0._wp, e%gain)
      rhs(nz) = e%coupling*ds%accel+e%bearing*ds%yaw+m%yaw_damping*ds%rate_y-m%yaw_spring*dx%cmd
      rhs(ny) = m%rotor_inertia*ds%accel+dot_product(e%shaft(1,:),[dx%twist,dx%gen_speed,ds%omega,du%generator])
      do b=1,nblade
         r = matmul(e%jac(:,:,b), [ds%q(:,b),ds%p(:,b),ds%a(:,b),ds%psi,ds%omega,ds%accel, &
                                   ds%pitch(b),ds%pitch_rate(b),ds%h,ds%rate_y,ds%acc_y])
         i = nmode*(b-1)
         rhs(i+1:i+nmode) = r(:nmode)
         rhs(ny:nz) = rhs(ny:nz)+r(nr:)
      end do
      if (.not.allocated(e%lin)) then
         dair%modal = du%force
         dair%torque = du%torque
      end if
      ! Scale the rotor equation like the mass-normalized modes so its large entries do not
      ! dominate pivot selection when solving for small load directions.
      left = e%left
      yaw_scale = 1
      if (m%yaw_free) then
         yaw_scale = sqrt(m%nacelle)
         left(nz,:) = left(nz,:)/yaw_scale
      end if
      rotor_scale = 1
      if (allocated(e%lin) .and. .not.m%prescribed) then
         rotor_scale = sqrt(m%rotor_inertia)
         left(ny,:) = left(ny,:)/rotor_scale
      end if
      stop_at = 0
      do trial=1,most
         y = rhs-[reshape(dair%modal,[ny-1]),sum(dair%torque),sum(dair%vertical)]
         y(nz) = merge(y(nz)/yaw_scale,0._wp,m%yaw_free)
         y(ny) = merge(0._wp, y(ny)/rotor_scale, m%prescribed)
         y = -solve(left, y)
         ds = moved(m, dh, half, du, dx, dfirst, reshape(y(:ny-1),[nmode,nblade]), y(ny), y(nz), e%gain)
         if (.not.allocated(e%lin)) return
         last = dair
         call air_jvp(m%air, e%lin, ds, last%angle, dair, message)
         if (message/='') return
         if (stop_at==0) then
            if (.not.m%prescribed) then
               torque_scale = max(maxval(abs(dair%torque)), rotor_scale*maxval(abs(dair%modal)))
               if (maxval(abs(dair%torque-last%torque))>1.e-12_wp*torque_scale) cycle
            end if
            if (m%yaw_free) then
               torque_scale = max(maxval(abs(dair%vertical)), yaw_scale*maxval(abs(dair%modal)))
               if (maxval(abs(dair%vertical-last%vertical))>1.e-12_wp*torque_scale) cycle
            end if
            if (.not.(near(dair%modal,last%modal) .and. near(dair%angle,last%angle))) cycle
            if (half>0) return
            ! Sample outputs use the section moments directly, outside the load convergence test.
            stop_at = trial+extra_iterations
         end if
         if (trial==stop_at) return
      end do
      message = 'tangent of the loads not converged'
   end subroutine

   pure logical function near(a, b)
      real(wp), intent(in) :: a(:,:), b(:,:)
      near = maxval(abs(a-b))<=1.e-12_wp*maxval(abs(a))
   end function

   ! Transpose of motion_direction. sbar is the cotangent of the solved motion, momentbar that of the
   ! section moments in the loads.
   subroutine reverse_motion(m, half, u, x, e, sbar, momentbar, xbar, hbar, ubar, message, gradient)
      type(WindSection), optional, intent(inout) :: gradient
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: half, momentbar(2,nblade)
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      type(Solved), intent(in) :: e
      type(RotorMotion), intent(in) :: sbar
      type(RotorState), intent(inout) :: xbar
      real(wp), intent(inout) :: hbar
      type(RotorInput), intent(inout) :: ubar
      character(*), intent(out) :: message
      type(RotorMotion) :: s
      type(AirLoads) :: airbar
      real(wp) :: mu(nz), last(nz), g(jdr), z(nmode,nmode), part(4), anglebar(nstation,nblade)
      real(wp) :: weights(nz,nz), windbar(3,naero,nblade), yaw_scale
      integer :: b, i, trial, stop_at
      message = ''
      z = modal(m,skew(zhat))
      weights = transpose(e%left)
      airbar%moment = momentbar
      mu = 0
      stop_at = 0
      do trial=1,most
         s = sbar
         if (allocated(e%lin)) then
            airbar%modal = -reshape(mu(:ny-1), [nmode,nblade])
            airbar%torque = -mu(ny)
            airbar%vertical = -mu(nz)
            call air_vjp(m%air, e%lin, airbar, s, anglebar, message, windbar)
            if (message/='') return
            s = sum_motion(s, sbar)
         end if
         last = mu
         mu(:ny-1) = reshape(s%a+half*s%p+half**2*s%q, [ny-1])
         mu(ny) = merge(0._wp, s%accel+half*s%omega+half**2*s%psi, m%prescribed)
         mu(nz) = merge(s%acc_y+half*s%rate_y+half**2*(s%yaw-e%gain*s%cmd_rate),0._wp,m%yaw_free)
         mu = -solve(weights, mu)
         if (.not.allocated(e%lin)) exit
         if (stop_at==0) then
            if (m%yaw_free) then
               yaw_scale = max(abs(mu(nz)), maxval(abs(mu(:ny-1)))/sqrt(m%nacelle))
               if (abs(mu(nz)-last(nz))>1.e-12_wp*yaw_scale) then
                  airbar%angle = anglebar
                  cycle
               end if
            end if
            if (maxval(abs(mu-last))<=1.e-12_wp*maxval(abs(mu)) .and. near(anglebar,airbar%angle)) then
               stop_at = trial+extra_iterations
            end if
         end if
         if (trial==stop_at) exit
         airbar%angle = anglebar
      end do
      if (trial>most) then
         message = 'adjoint of the loads not converged'
         return
      end if
      if (present(gradient)) call accumulate_wind(e%lin,windbar,gradient)
      do b=1,nblade
         i = nmode*(b-1)
         g = matmul([mu(i+1:i+nmode),mu(ny),mu(nz)], e%jac(:,:,b))
         s%q(:,b) = s%q(:,b)+g(jq+1:jq+nmode)
         s%p(:,b) = s%p(:,b)+g(jp+1:jp+nmode)
         s%psi = s%psi+g(jpsi)
         s%omega = s%omega+g(jomega)
         s%accel = s%accel+g(jaccel)
         s%pitch(b) = s%pitch(b)+g(jpitch)
         s%pitch_rate(b) = s%pitch_rate(b)+g(jrate)
         s%h = s%h+g(jh)
         s%rate_y = s%rate_y+g(jr)
         if (.not.allocated(e%lin)) ubar%force(:,b) = ubar%force(:,b)-mu(i+1:i+nmode)
      end do
      if (.not.allocated(e%lin)) ubar%torque = ubar%torque-mu(ny)
      part = mu(ny)*e%shaft(1,:)
      s%omega = s%omega+part(3)
      xbar%twist = xbar%twist+part(1)
      xbar%gen_speed = xbar%gen_speed+part(2)
      ubar%generator = ubar%generator+part(4)

      if (m%yaw_free) then
         s%accel = s%accel+e%coupling*mu(nz)
         s%yaw = s%yaw-e%gain*s%cmd_rate+e%bearing*mu(nz)
         xbar%yaw = xbar%yaw+s%yaw
         xbar%rate_y = xbar%rate_y+s%rate_y+half*s%yaw+m%yaw_damping*mu(nz)
         xbar%cmd = xbar%cmd-m%yaw_spring*mu(nz)
      end if
      hbar = hbar+s%h
      ubar%pitch = ubar%pitch+s%pitch
      ubar%pitch_rate = ubar%pitch_rate+s%pitch_rate
      if (m%prescribed) then
         ubar%accel = ubar%accel+s%accel
         ubar%omega = ubar%omega+s%omega
         ubar%psi = ubar%psi+s%psi
      else
         xbar%omega = xbar%omega+s%omega+half*s%psi
         xbar%psi = xbar%psi+s%psi
      end if
      do b=1,nblade
         associate (first => s%p(:,b)+half*s%q(:,b))
            xbar%v(:,b) = xbar%v(:,b)+first
            xbar%q(:,b) = xbar%q(:,b)+s%q(:,b)+u%pitch_rate(b)*matmul(first,z)
            ubar%pitch_rate(b) = ubar%pitch_rate(b)+dot_product(first,matmul(z,x%q(:,b)))
         end associate
      end do
   end subroutine

   pure type(RotorMotion) function sum_motion(a, b) result(c)
      type(RotorMotion), intent(in) :: a, b
      c = RotorMotion(a%psi+b%psi, a%omega+b%omega, a%accel+b%accel, a%h+b%h, a%q+b%q, a%p+b%p, a%a+b%a, &
                 a%pitch+b%pitch, a%pitch_rate+b%pitch_rate, a%yaw+b%yaw, a%rate_y+b%rate_y, &
                 a%acc_y+b%acc_y, a%cmd_rate+b%cmd_rate)
   end function

   ! End of the structural step whose midpoint is s, for a state and its solved midpoint or, with the
   ! same linear map, for their directions. The caller supplies the end velocity.
   subroutine finish(m, half, shaft, u, s, x)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: half, shaft(3,4)
      type(RotorInput), intent(in) :: u
      type(RotorMotion), intent(in) :: s
      type(RotorState), intent(inout) :: x
      real(wp) :: rates(2)
      rates = matmul(shaft(2:3,:),[x%twist,x%gen_speed,s%omega,u%generator])
      x%twist = x%twist+2*half*rates(1)
      x%gen_speed = x%gen_speed+2*half*rates(2)
      x%q = x%q+2*half*s%p
      x%yaw = x%yaw+2*half*s%rate_y
      x%rate_y = x%rate_y+2*half*s%acc_y
      x%cmd = x%cmd+2*half*s%cmd_rate
      if (.not.m%prescribed) then
         x%psi = x%psi+2*half*s%omega
         x%omega = x%omega+2*half*s%accel
      end if
   end subroutine

   ! One structural step from state x, with its solved midpoint e.
   subroutine advance(m, h, half, u, start, x, e, message)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, half
      type(RotorInput), intent(in) :: u
      type(Guess), intent(inout) :: start
      type(RotorState), intent(inout) :: x
      type(Solved), intent(out) :: e
      character(*), intent(out) :: message
      real(wp) :: z(nmode,nmode)
      integer :: b
      call balance_motion(m, h, half, u, x, start, e, message)
      if (message/='') return
      call finish(m, half, e%shaft, u, e%at, x)
      z = modal(m,skew(zhat))
      do b=1,nblade
         x%v(:,b) = e%first(:,b)+2*half*e%at%a(:,b)-u%pitch_rate(b)*matmul(z,x%q(:,b))
      end do
   end subroutine

   ! Direction (dh, du, dx) through the step from x with midpoint e.
   subroutine advance_direction(m, half, u, x, e, dh, du, dx, message)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: half, dh
      type(RotorInput), intent(in) :: u, du
      type(RotorState), intent(in) :: x
      type(Solved), intent(in) :: e
      type(RotorState), intent(inout) :: dx
      character(*), intent(out) :: message
      type(RotorMotion) :: ds
      type(AirLoads) :: dair
      real(wp) :: z(nmode,nmode)
      integer :: b
      call motion_direction(m, half, u, x, e, dh, du, dx, ds, dair, message)
      if (message/='') return
      call finish(m, half, e%shaft, du, ds, dx)
      z = modal(m,skew(zhat))
      do b=1,nblade
         dx%v(:,b) = ds%p(:,b)+half*ds%a(:,b)-matmul(z, u%pitch_rate(b)*dx%q(:,b) &
                     +du%pitch_rate(b)*(x%q(:,b)+2*half*e%at%p(:,b)))
      end do
   end subroutine

   ! Transpose of advance_direction. lambda holds the cotangent of the end state on entry and of the
   ! start state on return. hbar and ubar accumulate.
   subroutine reverse(m, half, u, x, e, lambda, hbar, ubar, message, gradient)
      type(WindSection), optional, intent(inout) :: gradient
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: half
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      type(Solved), intent(in) :: e
      type(RotorState), intent(inout) :: lambda
      real(wp), intent(inout) :: hbar
      type(RotorInput), intent(inout) :: ubar
      character(*), intent(out) :: message
      real(wp), parameter :: unread(2,nblade) = 0  ! a step passes on no section moments
      type(RotorMotion) :: sbar
      real(wp) :: z(nmode,nmode), part(4)
      integer :: b
      z = modal(m,skew(zhat))
      do b=1,nblade
         ubar%pitch_rate(b) = ubar%pitch_rate(b) &
                              -dot_product(lambda%v(:,b),matmul(z,x%q(:,b)+2*half*e%at%p(:,b)))
         lambda%q(:,b) = lambda%q(:,b)-u%pitch_rate(b)*matmul(lambda%v(:,b),z)
      end do
      sbar%p = 2*half*lambda%q+lambda%v
      sbar%a = half*lambda%v
      lambda%v = 0
      part = 2*half*matmul([lambda%twist,lambda%gen_speed],e%shaft(2:3,:))
      sbar%rate_y = 2*half*lambda%yaw
      sbar%acc_y = 2*half*lambda%rate_y
      sbar%cmd_rate = 2*half*lambda%cmd
      sbar%omega = part(3)
      ubar%generator = ubar%generator+part(4)
      lambda%twist = lambda%twist+part(1)
      lambda%gen_speed = lambda%gen_speed+part(2)
      if (.not.m%prescribed) then
         sbar%omega = sbar%omega+2*half*lambda%psi
         sbar%accel = 2*half*lambda%omega
      end if
      call reverse_motion(m, half, u, x, e, sbar, unread, lambda, hbar, ubar, message, gradient)
   end subroutine

   ! One driver interval from row a to row b, in equal structural steps. Given loads vary linearly,
   ! computed loads use the wind at the midpoint of each step. A prescribed rotor ends at the azimuth
   ! and speed of row b.
   subroutine advance_interval(m, h, dh, a, da, b, db, x, dx, message)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, dh
      type(RotorInput), intent(in) :: a, da, b, db
      type(RotorState), intent(inout) :: x, dx
      character(*), intent(out) :: message
      type(RotorState) :: from
      type(RotorInput) :: u
      type(Solved) :: e
      type(Guess) :: start
      real(wp) :: share, half
      integer :: j
      half = m%dt/m%substeps/2
      do j=1,m%substeps
         share = (j-0.5_wp)/m%substeps
         u = between(a,b,share,m%dt)
         from = x
         call advance(m, h, half, u, start, x, e, message)
         if (message/='') return
         call advance_direction(m, half, u, from, e, dh, between(da,db,share,m%dt), dx, message)
         if (message/='') return
      end do
      if (m%prescribed) then
         x%psi = b%psi
         x%omega = b%omega
         dx%psi = db%psi
         dx%omega = db%omega
      end if
   end subroutine

   ! Transpose of advance_interval at its start state x0.
   subroutine reverse_interval(m, h, a, b, x0, lambda, hbar, abar, bbar, message, gradient)
      type(WindSection), optional, intent(inout) :: gradient
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h
      type(RotorInput), intent(in) :: a, b
      type(RotorState), intent(in) :: x0
      type(RotorState), intent(inout) :: lambda
      real(wp), intent(inout) :: hbar
      type(RotorInput), intent(inout) :: abar, bbar
      character(*), intent(out) :: message
      type(RotorState) :: x(0:m%substeps)
      type(Solved), allocatable :: e(:)
      type(RotorInput) :: ubar
      type(Guess) :: start
      real(wp) :: half
      integer :: j
      half = m%dt/m%substeps/2
      allocate(e(m%substeps))
      x(0) = x0
      do j=1,m%substeps
         x(j) = x(j-1)
         call advance(m, h, half, between(a,b,share(j),m%dt), start, x(j), e(j), message)
         if (message/='') return
      end do
      if (m%prescribed) then
         bbar%psi = bbar%psi+lambda%psi
         bbar%omega = bbar%omega+lambda%omega
         lambda%psi = 0
         lambda%omega = 0
      end if
      do j=m%substeps,1,-1
         ubar = RotorInput()
         call reverse(m, half, between(a,b,share(j),m%dt), x(j-1), e(j), lambda, hbar, ubar, message, gradient)
         if (message/='') return
         call scatter(ubar, share(j), m%dt, abar, bbar)
      end do
   contains
      pure real(wp) function share(j)
         integer, intent(in) :: j
         share = (j-0.5_wp)/m%substeps
      end function
   end subroutine

   ! Loads at a sample from the same equations without a step. FAST.Farm gives a sample at the start
   ! of a low-resolution step the wind of the step before, so the wind is the limit from the left. It
   ! differs only where the inflow clock jumps. The yaw controller uses the time of the sample.
   subroutine sample_loads(m, h, dh, u, du, x, dx, air, dair, message)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, dh
      type(RotorInput), intent(in) :: u, du
      type(RotorState), intent(in) :: x, dx
      type(AirLoads), intent(out) :: air, dair
      character(*), intent(out) :: message
      type(Solved) :: e
      type(RotorMotion) :: ds
      type(Guess) :: start
      call balance_motion(m, h, 0._wp, u, x, start, e, message)
      if (message/='') return
      air = e%air
      call motion_direction(m, 0._wp, u, x, e, dh, du, dx, ds, dair, message)
   end subroutine

   ! Transpose of sample_loads for the section moments.
   subroutine reverse_sample(m, h, u, x, momentbar, xbar, hbar, ubar, message, gradient)
      type(WindSection), optional, intent(inout) :: gradient
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, momentbar(2,nblade)
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      type(RotorState), intent(inout) :: xbar
      real(wp), intent(inout) :: hbar
      type(RotorInput), intent(inout) :: ubar
      character(*), intent(out) :: message
      type(Solved) :: e
      type(Guess) :: start
      call balance_motion(m, h, 0._wp, u, x, start, e, message)
      if (message/='') return
      call reverse_motion(m, 0._wp, u, x, e, RotorMotion(), momentbar, xbar, hbar, ubar, message, gradient)
   end subroutine

   ! Blades at rest in the turning axes, in equilibrium with weight and centrifugal force at constant
   ! speed and pitch. Aerodynamic loads act from the first step on and do not enter. psi, Omega and the
   ! three yaw states are given on entry and stay as they are. The equilibrium leaves out the yaw rate,
   ! which is zero in a start from rest. The direction comes from the same equation.
   subroutine static_start(m, h, dh, u, du, x, dx)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h, dh
      type(RotorInput), intent(in) :: u, du
      type(RotorState), intent(inout) :: x, dx
      real(wp) :: r(nr), jac(nr,ncol)
      integer :: b
      x%twist = 0
      dx%twist = 0
      x%gen_speed = m%gear*x%omega
      dx%gen_speed = m%gear*dx%omega
      x%v = 0
      dx%v = 0
      do b=1,nblade
         call balance(m, b, h, u, x, r, jac)
         dx%q(:,b) = -solve(jac(:nmode,:nmode), jac(:nmode,jpsi)*dx%psi+jac(:nmode,jomega)*dx%omega &
                            +jac(:nmode,jpitch)*du%pitch(b)+jac(:nmode,jh)*dh)
      end do
   end subroutine

   ! Equilibrium of blade b, with the Jacobian at the solution. The equation is linear in q.
   subroutine balance(m, b, h, u, x, r, jac)
      type(RotorModel), intent(in) :: m
      integer, intent(in) :: b
      real(wp), intent(in) :: h
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(inout) :: x
      real(wp), intent(out) :: r(nr), jac(nr,ncol)
      real(wp), parameter :: rest(nmode) = 0
      call blade_terms(m, b, h, x%psi, x%omega, 0._wp, u%pitch(b), 0._wp, rest, rest, rest, r, jac)
      x%q(:,b) = -solve(jac(:nmode,:nmode), r(:nmode))
      call blade_terms(m, b, h, x%psi, x%omega, 0._wp, u%pitch(b), 0._wp, x%q(:,b), rest, rest, r, jac)
   end subroutine

   ! Transpose of static_start. The blade cotangents move into h, the first pitch, psi and Omega, and
   ! those of the yaw states pass through.
   subroutine reverse_start(m, h, u, x, lambda, hbar, ubar)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: h
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      type(RotorState), intent(inout) :: lambda
      real(wp), intent(inout) :: hbar
      type(RotorInput), intent(inout) :: ubar
      type(RotorState) :: same
      real(wp) :: r(nr), jac(nr,ncol), g(ncol)
      integer :: b
      same = x
      do b=1,nblade
         call balance(m, b, h, u, same, r, jac)
         g = -matmul(solve(transpose(jac(:nmode,:nmode)),lambda%q(:,b)),jac(:nmode,:))
         lambda%psi = lambda%psi+g(jpsi)
         lambda%omega = lambda%omega+g(jomega)
         ubar%pitch(b) = ubar%pitch(b)+g(jpitch)
         hbar = hbar+g(jh)
      end do
      lambda%omega = lambda%omega+m%gear*lambda%gen_speed
      lambda%twist = 0
      lambda%gen_speed = 0
      lambda%q = 0
      lambda%v = 0
   end subroutine

   subroutine observe_rotor(m, u, du, x, dx, air, dair, y, dy)
      type(RotorModel), intent(in) :: m
      type(RotorInput), intent(in) :: u, du
      type(RotorState), intent(in) :: x, dx
      type(AirLoads), intent(in) :: air, dair
      real(wp), intent(out) :: y(:), dy(:)
      real(wp) :: gain
      integer :: i
      gain = m%efficiency/1000
      do i=1,m%ny
         select case (m%kind(i))
         case (out_displacement)
            y(i) = dot_product(m%weight(:,i),x%q(:,m%blade(i)))
            dy(i) = dot_product(m%weight(:,i),dx%q(:,m%blade(i)))
         case (out_velocity)
            y(i) = dot_product(m%weight(:,i),x%v(:,m%blade(i)))
            dy(i) = dot_product(m%weight(:,i),dx%v(:,m%blade(i)))
         case (out_azimuth)
            y(i) = x%psi/degree
            dy(i) = dx%psi/degree
         case (out_speed)
            y(i) = x%omega/rpm
            dy(i) = dx%omega/rpm
         case (out_yaw)
            y(i) = x%yaw/degree
            dy(i) = dx%yaw/degree
         case (out_yaw_rate)
            y(i) = x%rate_y/degree
            dy(i) = dx%rate_y/degree
         case (out_twist)
            y(i) = x%twist
            dy(i) = dx%twist
         case (out_gen_speed)
            y(i) = x%gen_speed/rpm
            dy(i) = dx%gen_speed/rpm
         case (out_moment)
            y(i) = air%moment(1,m%blade(i))
            dy(i) = dair%moment(1,m%blade(i))
         case (out_physical_moment)
            y(i) = air%moment(2,m%blade(i))
            dy(i) = dair%moment(2,m%blade(i))
         case (out_power)
            y(i) = gain*u%generator*x%gen_speed
            dy(i) = gain*(du%generator*x%gen_speed+u%generator*dx%gen_speed)
         end select
      end do
   end subroutine

   subroutine reverse_observe(m, u, x, seed, lambda, momentbar, ubar)
      type(RotorModel), intent(in) :: m
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      real(wp), intent(in) :: seed(:)
      type(RotorState), intent(inout) :: lambda
      real(wp), intent(inout) :: momentbar(2,nblade)
      type(RotorInput), intent(inout) :: ubar
      real(wp) :: gain
      integer :: i, b
      gain = m%efficiency/1000
      do i=1,m%ny
         b = m%blade(i)
         select case (m%kind(i))
         case (out_displacement)
            lambda%q(:,b) = lambda%q(:,b)+seed(i)*m%weight(:,i)
         case (out_velocity)
            lambda%v(:,b) = lambda%v(:,b)+seed(i)*m%weight(:,i)
         case (out_azimuth)
            lambda%psi = lambda%psi+seed(i)/degree
         case (out_speed)
            lambda%omega = lambda%omega+seed(i)/rpm
         case (out_yaw)
            if (m%yaw_free) lambda%yaw = lambda%yaw+seed(i)/degree
         case (out_yaw_rate)
            if (m%yaw_free) lambda%rate_y = lambda%rate_y+seed(i)/degree
         case (out_twist)
            lambda%twist = lambda%twist+seed(i)
         case (out_gen_speed)
            lambda%gen_speed = lambda%gen_speed+seed(i)/rpm
         case (out_moment)
            momentbar(1,b) = momentbar(1,b)+seed(i)
         case (out_physical_moment)
            momentbar(2,b) = momentbar(2,b)+seed(i)
         case (out_power)
            lambda%gen_speed = lambda%gen_speed+seed(i)*gain*u%generator
            ubar%generator = ubar%generator+seed(i)*gain*x%gen_speed
         end select
      end do
   end subroutine

   pure function identity() result(a)
      real(wp) :: a(nmode,nmode)
      integer :: i
      a = 0
      do i=1,nmode
         a(i,i) = 1
      end do
   end function
end module
